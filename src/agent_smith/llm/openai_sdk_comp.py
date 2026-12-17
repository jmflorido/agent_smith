import argparse
import logging
import sys
import time
from pathlib import Path

from icecream import ic
from pydantic import SecretStr
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    InternalServerError,
    OpenAI,
    RateLimitError,
)
from openai.types.chat import ChatCompletionMessageParam

from agent_smith.llm.cooling_manager import CoolingManager
from agent_smith.llm.provider_fact import ProviderFactory
from agent_smith.models.llm_errors import LLMError
from agent_smith.models.llm_provider import LLMProvider
from agent_smith.models.llm_response import LLMResponse
from utils.constants import Constants
from utils.files_utils import FilesUtils, FileUtilsError
from utils.logger import setup_logging

# from dotenv import load_dotenv


logger = logging.getLogger(__name__)
ic.configureOutput(includeContext=True, contextAbsPath=False)

# load_dotenv()


def parse_args() -> argparse.Namespace:
    """Parse the agent's command-line arguments.

    Returns:
        argparse.Namespace: Task file, output path and optional model
            name and provider URL.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-file", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--model-name", default=None)
    parser.add_argument("--provider-url", default=None)
    return parser.parse_args()


class LLM(LLMProvider):
    """LLM provider for OpenAI-compatible APIs with endpoint fallback.

    Tries the configured endpoints in turn, skipping keys in cooldown,
    until one returns a valid response.
    """

    def __init__(
        self,
        cli_model_name: str | None = None,
        cli_provider_url: str | None = None,
        timeout: float = 30,
        max_retries: int = 0,
    ) -> None:
        """Load the endpoints and set up the cooldown manager.

        Args:
            cli_model_name (str | None, optional): Model requested from
                the CLI. Defaults to None.
            cli_provider_url (str | None, optional): Provider URL
                requested from the CLI. Defaults to None.
            timeout (float, optional): Network timeout in seconds for
                each request. Defaults to 30.
            max_retries (int, optional): Internal retries of the OpenAI
                SDK per request. Defaults to 0.

        Raises:
            LLMError: If the providers configuration cannot be loaded or
                no endpoint matches the CLI arguments.
        """

        self._files = FilesUtils()
        self._timeout = timeout
        self._max_retries = max_retries
        self._providers = ProviderFactory(
            cli_model_name=cli_model_name, cli_provider_url=cli_provider_url
        )._get_endpoints()
        self._cooling_manager = CoolingManager()

    def _create_client(
        self,
        api_key: SecretStr,
        base_url: str,
    ) -> OpenAI:
        """Create an OpenAI client with the configured timeout and retries.

        Args:
            api_key (SecretStr): API key of the endpoint; its value is
                only revealed here, when passed to the client.
            base_url (str): Base URL of the provider API.

        Returns:
            OpenAI: Client ready to send requests.
        """

        return OpenAI(
            api_key=api_key.get_secret_value(),
            base_url=base_url,
            timeout=self._timeout,
            max_retries=self._max_retries,
        )

    def generate(
        self,
        input_prompt: list[ChatCompletionMessageParam],
        max_tokens: int = 300,
        stop: list[str] | None = None,
    ) -> LLMResponse:
        """Send the prompt and return the first valid response.

        On errors, empty answers or truncated answers it moves to the
        next endpoint, for up to `Constants.MAX_ROUNDS_GEN` rounds. A 429
        puts the key in cooldown; a success clears it. Truncated answers
        raise `max_tokens` by 30%, up to `Constants.MAX_TOKENS_LOOP`.
        Tokens are accumulated across all attempts.

        Args:
            input_prompt (list[ChatCompletionMessageParam]): Chat messages
                to send.
            max_tokens (int, optional): Initial output token limit.
                Defaults to 300.
            stop (list[str] | None, optional): Stop sequences; only the
                first 4 are sent. Defaults to None.

        Returns:
            LLMResponse: Text, accumulated tokens, total latency, the
                endpoint used and the number of retries.

        Raises:
            LLMError: If there are no endpoints or none returns a valid
                response. It carries the tokens, latency and retries
                spent.
        """

        if not self._providers:
            raise LLMError(
                "There is a problem with suppliers in the "
                f"{Constants.MODELS_PATH} file. Check the API definitions."
            )

        retries = 0
        total_in_tokens = 0
        total_out_tokens = 0
        start_time = time.perf_counter()
        loops = 0
        i = 0

        while (
            i < len(self._providers)
            and loops < len(self._providers) * Constants.MAX_ROUNDS_GEN
        ):
            loops += 1
            if self._cooling_manager._key_in_cooldown(
                self._providers[i].api_code
            ):
                logger.warning(
                    "[%s - %s] is in cooling status. "
                    "Trying next endpoint...",
                    self._providers[i].api_code,
                    self._providers[i].model,
                )
                i = (i + 1) % len(self._providers)
                continue
            try:
                logger.info(
                    "Using: [%s - %s] from %s provider.",
                    self._providers[i].api_code,
                    self._providers[i].model,
                    self._providers[i].provider,
                )

                # == Creating the LLM client ==
                client = self._create_client(
                    api_key=self._providers[i].api_key,
                    base_url=self._providers[i].base_url,
                )

                # == Getting the response ==
                response = client.chat.completions.create(
                    model=self._providers[i].model,
                    messages=input_prompt,
                    stop=(stop[:4] if stop else None),  # OpenAI only admits 4
                    max_tokens=max_tokens,
                    extra_body=self._providers[i].extra_body,
                )
                # ic(response)

            # == Posible EXCEPTIONS ==
            # 429 error code
            except RateLimitError as e:
                retries += 1
                logger.info(
                    "[%s] is going to be added to the cooling list: %s \n%s",
                    self._providers[i].api_code,
                    Constants.COOLDOWN_LLM_PATH,
                    e.message,
                )
                try:
                    self._cooling_manager._add_cooldown(
                        api_code=self._providers[i].api_code, error=e
                    )
                except (LLMError, OSError, FileUtilsError):
                    logger.warning(
                        "[%s] couldn't be added to '%s'. "
                        "Please, check the folder/file permissions",
                        self._providers[i].api_code,
                        Constants.COOLDOWN_LLM_PATH,
                    )
                i = (i + 1) % len(self._providers)
                continue
            # 503 error code
            except InternalServerError as e:
                retries += 1
                logger.warning(
                    "[%s] Server is overloaded or is not responding.\n%s"
                    " Trying next endpoint...",
                    self._providers[i].provider,
                    e.message,
                )
                i = (i + 1) % len(self._providers)
                continue
            except APIStatusError as e:
                retries += 1
                logger.warning(
                    "[%s] %s: " "%s. Trying next endpoint...",
                    self._providers[i].provider,
                    e.status_code,
                    e.message,
                )
                i = (i + 1) % len(self._providers)
                continue
            except APITimeoutError as e:
                retries += 1
                logger.warning(
                    "[%s] reached timeout of %.2f s \n%s",
                    self._providers[i].provider,
                    self._timeout,
                    e.message,
                )
                i = (i + 1) % len(self._providers)
                continue
            except APIConnectionError as e:
                retries += 1
                logger.warning(
                    "[%s] %s. " "Trying next endpoint...",
                    self._providers[i].provider,
                    e.message,
                )
                i = (i + 1) % len(self._providers)
                continue

            # == Getting the response text
            llm_out_msg = (
                response.choices[0].message.content
                if response.choices
                else None
            )

            if response.usage:
                total_in_tokens += response.usage.prompt_tokens
                total_out_tokens += response.usage.completion_tokens

            # Respones cut due to max_tokens reached
            if (
                response.choices
                and response.choices[0].finish_reason == "length"
            ):
                logger.warning(
                    "[%s - %s - %s] reached its limit. Trying next...",
                    self._providers[i].provider,
                    self._providers[i].model,
                    self._providers[i].api_code,
                )
                retries += 1
                new_max_tokens = int(max_tokens * 1.3)  # Adding 30% max_tokens
                max_tokens = min(new_max_tokens, Constants.MAX_TOKENS_LOOP)
                i = (i + 1) % len(self._providers)
                continue

            # Empty response
            if not llm_out_msg or response.usage is None:
                logger.warning(
                    "[%s - %s] Not response received. Trying next...",
                    self._providers[i].provider,
                    self._providers[i].model,
                )
                retries += 1
                i = (i + 1) % len(self._providers)
                continue

            try:
                self._cooling_manager._remove_cooldown(
                    self._providers[i].api_code
                )
            except (LLMError, OSError, FileUtilsError, ValueError):
                logger.warning(
                    "[%s] couldn't be removed from '%s'. "
                    "Please, check the folder/file permissions",
                    self._providers[i].api_code,
                    Constants.COOLDOWN_LLM_PATH,
                )
            return LLMResponse(
                text=llm_out_msg,
                input_tokens=total_in_tokens,
                output_tokens=total_out_tokens,
                total_tokens=total_in_tokens + total_out_tokens,
                latency_ms=(time.perf_counter() - start_time) * 1000,
                api_url=self._providers[i].base_url,
                model_name=self._providers[i].model,
                retries=retries,
            )
        raise LLMError(
            message="No LLM provider returned a valid response",
            input_tokens=total_in_tokens,
            output_tokens=total_out_tokens,
            latency_ms=(time.perf_counter() - start_time) * 1000,
            retries=retries,
        )


if __name__ == "__main__":
    setup_logging(show_log=False)

    try:
        args = parse_args()
        my_LLM = LLM(
            timeout=50,
            max_retries=0,
            cli_provider_url=args.provider_url,
            cli_model_name=args.model_name,
        )
        task = "Write a function to sum the first 100 numbers."

        input_prompt: list[ChatCompletionMessageParam] = [
            {"role": "system", "content": Constants.SYSTEM_PROMPT},
            {"role": "user", "content": task},
        ]

        response = my_LLM.generate(
            input_prompt=input_prompt,
            max_tokens=300,
            stop=["</code>", "</tool_call>", "Observation:"],
        )
    except Exception as e:
        # print(f"Input Tokens: {e.input_tokens}")
        logger.error(f"{e}. Error getting the LLM response.")
        sys.exit(1)

    ic(response.text)
    ic(response.input_tokens)
    ic(response.output_tokens)
    ic(response.total_tokens)
    ic(response.latency_ms)
    ic(response.retries)
