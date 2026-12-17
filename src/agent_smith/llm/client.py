import argparse
import logging
import sys
import time
from pathlib import Path

from icecream import ic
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
from utils.files_utils import FilesUtils
from utils.logger import setup_logging

# from dotenv import load_dotenv


logger = logging.getLogger(__name__)
ic.configureOutput(includeContext=True, contextAbsPath=False)

# load_dotenv()
#
# ===========================TODO's==============================
# [] Gestionar el tiempo de enfriamiento. Parametro retry-after en response
# [] Secuencias de parada recortadas sin avisar (línea 237). Si alguna vez
#   pasas más de 4 secuencias de parada, el recorte de stop[:4] descarta las
#   sobrantes en silencio. Al menos debería registrarlo en el log.
# [] Errores que no son culpa del proveedor (línea 261). APIStatusError
#   también incluye errores 400 provocados por tu propia petición, por ejemplo
#   un contexto demasiado largo. Esos fallarán con todos los proveedores,
#   así que pasar al siguiente solo hace perder tiempo. Un 401, en cambio,
#   significa una clave inválida y merece apartarla.


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-file", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--model-name", default=None)
    parser.add_argument("--provider-url", default=None)
    return parser.parse_args()


class LLM(LLMProvider):

    def __init__(
        self,
        cli_model_name: str | None = None,
        cli_provider_url: str | None = None,
        timeout: float = 30,
        max_retries: int = 0,
    ) -> None:

        self._files = FilesUtils()
        self._timeout = timeout
        self._max_retries = max_retries
        self._providers = ProviderFactory(
            cli_model_name=cli_model_name,
            cli_provider_url=cli_provider_url)._get_endpoints()
        self._cooling_manager = CoolingManager()

    def _create_client(
        self,
        api_key: str | None,
        base_url: str,
    ) -> OpenAI:

        return OpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=self._timeout,
            max_retries=self._max_retries,
        )

    def generate(
        self,
        input_prompt: list[ChatCompletionMessageParam],
        max_tokens: int = 500,
        stop: list[str] | None = None,
    ) -> LLMResponse:

        if not self._providers:
            raise LLMError(
                "There is a problem with suppliers in the "
                f"{Constants.MODELS_PATH} file"
            )
        try:
            self._cooling_manager._remove_cooldown()
        except LLMError as e:
            logger.warning("Could not clean the cooldown file: %s", e)

        retries = 0
        cum_in_tokens = 0
        cum_out_tokens = 0
        start_time = time.perf_counter()
        for llm in self._providers:
            if self._cooling_manager._key_in_cooldown(llm.api_code):
                logger.warning(
                    "[%s - %s] is in cooling status. "
                    "Trying next endpoint...",
                    llm.api_code,
                    llm.model,
                )
                continue
            try:
                logger.info(
                    "Using: [%s - %s] from %s provider.",
                    llm.api_code,
                    llm.model,
                    llm.provider,
                )

                # == Creating the LLM client ==
                client = self._create_client(
                    api_key=llm.api_key,
                    base_url=llm.base_url,
                )

                # == Getting the response ==
                response = client.chat.completions.create(
                    model=llm.model,
                    messages=input_prompt,
                    stop=(stop[:4] if stop else None),  # OpenAI only admits 4
                    max_tokens=max_tokens,
                    extra_body=llm.extra_body,
                )
                # ic(response)

            # == Posible EXCEPTIONS ==
            # 429 error code
            except RateLimitError as e:
                retries += 1
                logger.info(
                    "[%s] is going to be added to the cooling list: %s \n%s",
                    llm.api_code,
                    Constants.COOLDOWN_LLM_PATH,
                    e.message
                )
                try:
                    self._cooling_manager._add_cooldown(llm.api_code)
                except LLMError:
                    logger.warning(
                        "[%s] couldn't be added to '%s'. "
                        "Please, check the folder/file permissions",
                        llm.api_code,
                        Constants.COOLDOWN_LLM_PATH,
                    )
                continue
            # 503 error code
            except InternalServerError as e:
                retries += 1
                logger.warning(
                    "[%s] Server is overloaded or is not responding.\n%s"
                    " Trying next endpoint...",
                    llm.provider,
                    e.message
                )
                continue
            except APIStatusError as e:
                retries += 1
                logger.warning(
                    "[%s] %s: " "%s. Trying next endpoint...",
                    llm.provider,
                    e.status_code,
                    e.message,
                )
                continue
            except APITimeoutError as e:
                retries += 1
                logger.warning(
                    "[%s] reached timeout of %.2f s \n%s",
                    llm.provider,
                    self._timeout,
                    e.message,
                )
                continue
            except APIConnectionError as e:
                retries += 1
                logger.warning(
                    "[%s] %s. " "Trying next endpoint...",
                    llm.provider,
                    e.message,
                )
                continue

            # == Getting the response text
            llm_out_msg = (
                response.choices[0].message.content
                if response.choices
                else None
            )

            if response.usage:
                cum_in_tokens += response.usage.prompt_tokens
                cum_out_tokens += response.usage.completion_tokens

            # Respones cut due to max_tokens reached
            if (
                response.choices
                and response.choices[0].finish_reason == "length"
            ):
                logger.warning(
                    "[%s - %s - %s] reached its limit. Trying next...",
                    llm.provider,
                    llm.model,
                    llm.api_code,
                )
                retries += 1
                new_max_tokens = int(max_tokens * 1.3)  # Adding 30% max_tokens
                max_tokens = min(new_max_tokens, Constants.MAX_TOKENS_LOOP)
                continue

            # Empty response
            if not llm_out_msg or response.usage is None:
                logger.warning(
                    "[%s - %s] Not response received. Trying next...",
                    llm.provider,
                    llm.model,
                )
                retries += 1
                continue

            return LLMResponse(
                text=llm_out_msg,
                input_tokens=cum_in_tokens,
                output_tokens=cum_out_tokens,
                total_tokens=cum_in_tokens + cum_out_tokens,
                latency_ms=(time.perf_counter() - start_time) * 1000,
                api_url=llm.base_url,
                model_name=llm.model,
                retries=retries,
            )
        raise LLMError(
            message="No LLM provider returned a valid response",
            input_tokens=cum_in_tokens,
            output_tokens=cum_out_tokens,
            latency_ms=(time.perf_counter() - start_time) * 1000,
            retries=retries)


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
    # my_LLM._cooling_manager._add_cooldown("GEMINI_API_KEY")
