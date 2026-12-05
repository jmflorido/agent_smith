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
from pydantic import ValidationError

from agent_smith.models.llm_errors import LLMError
from agent_smith.models.llm_provider import Config, LLMProvider
# from agent_smith.models.llm_response import LLMResponse
from agent_smith.models.step_metrics import StepMetrics
from utils.constants import MODELS_PATH, SYSTEM_PROMPT
from utils.logger import setup_logging

logger = logging.getLogger()

ic.configureOutput(includeContext=True, contextAbsPath=False)

# load_dotenv()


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
                on each provider before failing. Defaults to 3.

        Raises:
            OSError: If the providers file cannot be read.
            pydantic.ValidationError: If the providers file is not valid.
        """
        try:
            self.providers = self._load_providers()
        except LLMError as e:
            print(e)
            sys.exit(1)
        self.timeout = timeout
        self.max_retries = max_retries

    def _load_providers(self) -> list[LLMProvider]:
        """Load the LLM providers from the file at `MODELS_PATH`.

        Returns:
            list[LLMProvider]: Providers in the order they will be tried.

        Raises:
            OSError: If the file cannot be read.
            pydantic.ValidationError: If the content is not valid.
        """
        try:
            with open(MODELS_PATH) as mp:
                data = mp.read()
            providers = Config.model_validate_json(data).providers
        except FileNotFoundError as e:
            logger.error(f"The {MODELS_PATH} config file was not found!.")
            raise LLMError(e)
            # return []
        except PermissionError as e:
            logger.error(
                f"The {MODELS_PATH} config file cannot be read!. "
                "Please, check file permissions!."
            )
            raise LLMError(e)
            # return []
        except ValidationError as e:
            logger.error(
                f"The {MODELS_PATH} config file is corrupted. "
                "Please, check the json format."
            )
            raise LLMError(e)

        return providers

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
            timeout=self.timeout,
            max_retries=self.max_retries,
        )

    def _update_models(self) -> None:
        """Save the current providers to the file at `MODELS_PATH`.

        Persists runtime state such as `cooling_until` between runs. The
        data is written to a temporary file that then replaces the
        original, so an interrupted write leaves the original intact.

        Raises:
            OSError: If the file cannot be written or replaced.
        """
        data = Config(providers=self.providers).model_dump_json(indent=4)
        tmp = Path(MODELS_PATH).with_suffix(".tmp")
        tmp.write_text(data)
        tmp.replace(MODELS_PATH)

    def generate(
        self,
        input_msg: str,
        max_tokens: int = 500,
        stop: list[str] | None = None,
    ) -> StepMetrics:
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
        if not self.providers:
            raise LLMError(
                f"There is a problem with suppliers in the {MODELS_PATH} file"
            )
        for llm in self.providers:
            api_key = os.getenv(llm.api_key_env)
            if not api_key:
                logger.debug(
                    f"{llm.model} has not API Key. " f"Trying next provider..."
                )
                continue
            if (
                llm.cooling_until is not None
                and datetime.now() < llm.cooling_until
            ):
                logger.debug(
                    f"{llm.model} is cooling down. " f"Trying next provider..."
                )
                continue
            else:
                llm.cooling_until = None
            try:
                print(
                    f"\nUsing model: {llm.model} from {llm.provider} provider."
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
                    messages=[
                        {
                            "role": "developer",
                            "content": SYSTEM_PROMPT,
                        },
                        {"role": "user", "content": input_msg},
                    ],
                    stop=stop[:4] if stop else None,  # OpenAI only admits 4
                    max_tokens=max_tokens,
                    extra_body=llm.extra_body,
                )
                elapsed_ms = (time.perf_counter() - start_time) * 1000
                ic(elapsed_ms)

            # == Posible exceptions ==
            except RateLimitError:
                retries += 1
                llm.cooling_until = datetime.now() + timedelta(days=1)
                self._update_models()
                logger.warning(
                    f"[{llm.provider}] change to cooling down, "
                    f"Trying next provider..."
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
                    f"[{llm.provider}] reach timeout of {self.timeout}"
                )
                continue
            except APIConnectionError as e:
                retries += 1
                logger.warning(
                    f"\n[{llm.provider}] {e.message}. Trying next provider..."
                )
                continue

            # == Getting the response text
            llm_out_msg = (
                response.choices[0].message.content
                if response.choices
                else None
            )

            if not llm_out_msg or response.usage is None:
                print(f"[{llm.provider}] Incomplete response. Trying next...")
                retries += 1
                continue

            return StepMetrics(
                step=0,  # Overwrite when the loop starts
                input_tokens=response.usage.prompt_tokens,
                output_tokens=response.usage.completion_tokens,
                request_time_ms=elapsed_ms,
                api_url=llm.base_url,
                model_name=llm.model,
                llm_output=llm_out_msg,
                retries=retries
            )
        raise LLMError("No LLM provider returned a valid response")


if __name__ == "__main__":
    setup_logging(show_log=False)
    my_LLM = LLM(timeout=50, max_retries=0)

    try:
        response = my_LLM.generate(
            input_msg="Calculate the sum of the first 100 numbers.",
            max_tokens=250,
            stop=["<end_code>", "</tool_call>", "Observation:"],
        )
    except Exception as e:
        logger.error(f"{e}. Error getting the LLM response.")
        sys.exit(1)

    ic(response.llm_output)
    ic(response.input_tokens)
    ic(response.output_tokens)
    ic(response.retries)
