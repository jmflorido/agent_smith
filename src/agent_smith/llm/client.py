import argparse
import logging
import os
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

# from dotenv import load_dotenv
from icecream import ic
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    OpenAI,
    RateLimitError,
)
from openai.types.chat import ChatCompletionMessageParam

from agent_smith.models.llm_errors import LLMError
from agent_smith.models.llm_provider import Config, LLMProvider
from agent_smith.models.llm_response import LLMResponse
from utils.constants import Constants
from utils.files_utils import FilesUtils, FileUtilsError
from utils.logger import setup_logging

logger = logging.getLogger(__name__)
ic.configureOutput(includeContext=True, contextAbsPath=False)

# load_dotenv()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-file", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--model-name", default=None)
    parser.add_argument("--provider-url", default=None)
    return parser.parse_args()


class LLM:
    """Client that queries LLM providers in order until one succeeds.

    Providers are loaded from the JSON file at `MODELS_PATH` on creation.
    """

    def __init__(self, timeout: float = 30, max_retries: int = 0) -> None:
        """Load the providers and store the request settings.

        Args:
            timeout (float, optional): Timeout in seconds passed to the
                OpenAI client. Defaults to 30.
            max_retries (int, optional): Retries the OpenAI client makes
                on each provider before failing. Defaults to 0.

        Raises:
            OSError: If the providers file cannot be read.
            pydantic.ValidationError: If the providers file is not valid.
        """
        self._files = FilesUtils()
        self._providers = self._load_providers()
        self._timeout = timeout
        self._max_retries = max_retries

    def _load_providers(self) -> list[LLMProvider]:
        """Load the LLM providers from the file at `MODELS_PATH`.

        Returns:
            list[LLMProvider]: Providers in the order they will be tried.

        Raises:
            LLMError: If the file cannot be read or is not valid JSON/schema.
        """
        try:
            config = self._files.load_model(
                Constants.MODELS_PATH,
                Config,
                alt_name="LLM providers config",
                raise_on_error=True,
            )
        except FileUtilsError as e:
            raise LLMError from e
        if config is None:
            raise LLMError(
                f"Could not load providers from '{Constants.MODELS_PATH}'."
            )

        return config.providers

    def _create_client(
        self,
        api_key: str,
        base_url: str,
    ) -> OpenAI:
        """Create an OpenAI client using the instance's request settings.

        Args:
            api_key (str): API key of the provider.
            base_url (str): Base URL of the provider's API.

        Returns:
            OpenAI: Client configured for the given provider.
        """

        return OpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=self._timeout,
            max_retries=self._max_retries,
        )

    def _create_cooldown_file(self) -> None:
        try:
            if not Path(Constants.COOLDOWN_LLM_PATH).exists():
                Path(Constants.COOLDOWN_LLM_PATH).parent.mkdir(
                    parents=True, exist_ok=True
                )
                empty_dict: dict[str, str] = {}
                # with open(Constants.COOLDOWN_LLM_PATH, mode="w") as fd:
                #     json.dump(empty_dict, fd)
                self._files.write_results(
                    results=empty_dict,
                    output_path=Path(Constants.COOLDOWN_LLM_PATH),
                    raise_on_error=True,
                )
        except (OSError, FileUtilsError) as e:
            logger.error(
                f"The {Path(Constants.COOLDOWN_LLM_PATH)} file"
                "couldn't be created to handle the APIs cooldown. "
                "Please, check the folder permissions."
            )
            raise OSError(e)

    def _remove_cooldown(self) -> None:
        if not Path(Constants.COOLDOWN_LLM_PATH).exists():
            return
        try:
            cooldowning = self._files.open_files(
                path=Constants.COOLDOWN_LLM_PATH,
                is_json=True,
            )
            if not cooldowning:
                return

            to_delete_keys = []

            now = datetime.now()

            for api_name, cool_date in cooldowning.items():
                cool_date_dt = datetime.fromisoformat(cool_date)
                if now >= cool_date_dt:
                    to_delete_keys.append(api_name)

            if to_delete_keys:
                for api_name in to_delete_keys:
                    cooldowning.pop(api_name, None)

                self._files.write_results(
                    results=cooldowning,
                    output_path=Constants.COOLDOWN_LLM_PATH,
                    atomic=True,
                    raise_on_error=True,
                )
        except ValueError as e:
            raise LLMError(e)

    def _add_cooldown(self, api_name: str) -> None:
        self._create_cooldown_file()
        cool_down_to = datetime.now() + timedelta(days=1)

        cooldowning = self._files.open_files(
            path=Constants.COOLDOWN_LLM_PATH, is_json=True, raise_on_error=True
        )
        if not isinstance(cooldowning, dict):
            raise LLMError(
                f"Invalid cooldown file: {Constants.COOLDOWN_LLM_PATH}"
            )

        cooldowning[api_name] = str(cool_down_to)

        self._files.write_results(
            results=cooldowning,
            output_path=Constants.COOLDOWN_LLM_PATH,
            atomic=True,
            raise_on_error=True,
        )

    def _key_in_cooldown(self, api_name: str) -> bool:
        if not Path(Constants.COOLDOWN_LLM_PATH).exists():
            return False

        cooldowning = self._files.open_files(
            path=Constants.COOLDOWN_LLM_PATH, is_json=True, raise_on_error=True
        )
        if not isinstance(cooldowning, dict):
            logger.warning(
                "Ignoring invalid cooldown file: %s",
                Constants.COOLDOWN_LLM_PATH,
            )
            return False
        for api in cooldowning.keys():
            if api == api_name:
                return True

        return False

    def generate(
        self,
        input_prompt: list[ChatCompletionMessageParam],
        max_tokens: int = 500,
        stop: list[str] | None = None,
    ) -> LLMResponse:
        """Generate a response using the first provider that succeeds.

        Providers are tried in order. Those without an API key in the
        environment, or still cooling down, are skipped. A provider that
        hits a rate limit is put to cool down for one day, and the change
        is saved to `MODELS_PATH`. Those that fail with any other API
        error, or return no text or token usage, are discarded for this
        call and the next one is tried.

        Args:
            input_msg (str): User message, sent after `SYSTEM_PROMPT`.
            max_tokens (int, optional): Maximum number of tokens to
                generate. Defaults to 500.
            stop (list[str] | None, optional): Sequences that stop the
                generation. Only the first 4 are used. Defaults to None.

        Returns:
            StepMetrics: Generated text and request metrics. `retries`
                counts failed providers, excluding the
                OpenAI client's own retries.

        Raises:
            LLError: If no providers are loaded, or if none of them
                returns a valid response.
            OSError: If the cooling state cannot be saved.
        """
        retries = 0
        if not self._providers:
            raise LLMError(
                "There is a problem with suppliers in the "
                f"{Constants.MODELS_PATH} file"
            )
        self._remove_cooldown()
        for llm in self._providers:
            for key in llm.api_key_env:
                api_key = os.getenv(key)
                if not api_key:
                    logger.debug(
                        f"{llm.model} has not API Key. "
                        f"Trying next provider..."
                    )
                    continue
                if self._key_in_cooldown(key):
                    logger.warning(
                        "[%s - %s] is in cooling status. "
                        "Trying next provider...",
                        key,
                        llm.model,
                    )
                    continue
                try:
                    logger.info(
                        "Using: [%s - %s] from %s provider.",
                        key,
                        llm.model,
                        llm.provider,
                    )
                    start_time = time.perf_counter()

                    # == Creating the LLM client ==
                    client = self._create_client(
                        api_key=api_key,
                        base_url=llm.base_url,
                    )

                    # == Getting the response ==
                    response = client.chat.completions.create(
                        model=llm.model,
                        messages=input_prompt,
                        stop=(
                            stop[:4] if stop else None
                        ),  # OpenAI only admits 4
                        max_tokens=max_tokens,
                        extra_body=llm.extra_body,
                    )

                    elapsed_ms = (time.perf_counter() - start_time) * 1000

                # == Posible exceptions ==
                except RateLimitError:
                    retries += 1
                    logger.info(
                        f"[{key}] is going to be added to the cooling list in "
                        f"{Constants.COOLDOWN_LLM_PATH}"
                    )
                    try:
                        self._add_cooldown(key)
                    except LLMError:
                        logger.warning(
                            f"[{key}] couldn't be added to "
                            f"{Constants.COOLDOWN_LLM_PATH}. "
                            f"Please, check the folder/file permissions"
                        )
                    continue
                except APIStatusError as e:
                    retries += 1
                    logger.warning(
                        f"[{llm.provider}] {e.status_code}: "
                        f"{e.message}. Trying next provider..."
                    )
                    continue
                except APITimeoutError:
                    retries += 1
                    logger.warning(
                        f"[{llm.provider}] reach timeout of {self._timeout}"
                    )
                    continue
                except APIConnectionError as e:
                    retries += 1
                    logger.warning(
                        f"\n[{llm.provider}] {e.message}. "
                        "Trying next provider..."
                    )
                    continue

                # == Getting the response text
                llm_out_msg = (
                    response.choices[0].message.content
                    if response.choices
                    else None
                )

                if not llm_out_msg or response.usage is None:
                    logger.warning(
                        "[%s] Incomplete response. Trying next...",
                        llm.provider,
                    )
                    retries += 1
                    continue
                # ic(response)
                return LLMResponse(
                    output_text=llm_out_msg,
                    input_tokens=response.usage.prompt_tokens,
                    output_tokens=response.usage.completion_tokens,
                    total_tokens=response.usage.total_tokens,
                    request_time_ms=elapsed_ms,
                    api_url=llm.base_url,
                    model_name=llm.model,
                    retries=retries,
                )
        raise LLMError("No LLM provider returned a valid response")


if __name__ == "__main__":
    setup_logging(show_log=False)

    try:
        args = parse_args()
        my_LLM = LLM(timeout=50, max_retries=0)
        task = "Write a function to sum the first 100 numbers."

        input_prompt: list[ChatCompletionMessageParam] = [
            {"role": "system", "content": Constants.SYSTEM_PROMPT},
            {"role": "user", "content": task},
        ]

        response = my_LLM.generate(
            input_prompt=input_prompt,
            max_tokens=250,
            stop=["</code>", "</tool_call>", "Observation:"],
        )
    except Exception as e:
        logger.error(f"{e}. Error getting the LLM response.")
        sys.exit(1)

    ic(response.output_text)
    ic(response.input_tokens)
    ic(response.output_tokens)
    ic(response.total_tokens)
    ic(response.retries)
