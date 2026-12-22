import argparse
import logging
import math
import random
import sys
import time
from pathlib import Path
from typing import cast

from icecream import ic
from openai import (
    APIConnectionError,
    APIError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    BadRequestError,
    InternalServerError,
    NotFoundError,
    OpenAI,
    PermissionDeniedError,
)
from openai import RateLimitError as OpenAIRateLimitError
from openai.types.chat import ChatCompletionMessageParam
from pydantic import SecretStr

from agent_smith.llm.cooling_manager import CoolingManager
from agent_smith.llm.provider_fact import ProviderFactory
from agent_smith.models.llm_errors import (
    LLMError,
    ProviderError,
    QuotaExceededError,
    RateLimitError,
)
from agent_smith.models.llm_provider import ChatMessage, LLMProvider
from agent_smith.models.llm_response import LLMResponse
from agent_smith.models.provider_endpoint import ProviderEndpoint
from utils.constants import Constants
from utils.files_utils import FileUtilsError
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
        api_timeout: float = 30,
        api_max_retries: int = 0,
    ) -> None:
        """Load the endpoints and set up the cooldown manager.

        Args:
            cli_model_name (str | None, optional): Model requested from
                the CLI. Defaults to None.
            cli_provider_url (str | None, optional): Provider URL
                requested from the CLI. Defaults to None.
            api_timeout (float, optional): Maximum network timeout in
                seconds for each request. Defaults to 30.
            api_max_retries (int, optional): Internal retries of the
                OpenAI SDK per request. Defaults to 0.

        Raises:
            LLMError: If the providers configuration cannot be loaded or
                no endpoint matches the CLI arguments.
        """

        self._api_timeout = api_timeout
        self._api_max_retries = api_max_retries
        self._endpoints = ProviderFactory(
            cli_model_name=cli_model_name, cli_provider_url=cli_provider_url
        ).get_endpoints()
        self._avoided_endpoints: set[tuple[str, str, str]] = set()
        self._quota_exceeded: set[tuple[str, str, str]] = set()
        self._cooling_manager = CoolingManager()

    def _create_client(
        self, api_key: SecretStr, base_url: str, timeout: float
    ) -> OpenAI:
        """Create an OpenAI client with the given timeout.

        Args:
            api_key (SecretStr): API key of the endpoint; its value is
                only revealed here, when passed to the client.
            base_url (str): Base URL of the provider API.
            timeout (float): Network timeout in seconds for the request.

        Returns:
            OpenAI: Client ready to send requests.
        """

        return OpenAI(
            api_key=api_key.get_secret_value(),
            base_url=base_url,
            # timeout=self._api_timeout,
            timeout=timeout,
            max_retries=self._api_max_retries,
        )

    def _endpoint_id(self, endpoint: ProviderEndpoint) -> tuple[str, str, str]:
        """Return the (api_code, model, base_url) key of an endpoint."""
        return (endpoint.api_code, endpoint.model, endpoint.base_url)

    def _backoff(
        self,
        failures: int,
        elapsed_time: float,
        max_proc_time: float,
    ) -> None:
        """Sleep with exponential backoff and jitter before a retry.

        The wait is `2**failures` seconds, capped at
        `Constants.MAX_BACKOFF_S`, plus up to 0.5 s of random jitter. It
        never sleeps past the remaining time budget.

        Args:
            failures (int): Transient failures so far in this call.
            elapsed_time (float): Seconds spent since the call started.
            max_proc_time (float): Time budget of the call in seconds.
        """
        sleep_time = min(
            2**failures, Constants.MAX_BACKOFF_S
        ) + random.uniform(0, 0.5)

        time.sleep(min(sleep_time, max(0, max_proc_time - elapsed_time)))

    def _disable_endpoint(
        self, error: APIStatusError, endpoint: ProviderEndpoint
    ) -> None:
        """Discard endpoints for the rest of the run after a key error.

        A 404 discards only the failing endpoint (wrong model or URL). A
        401 or 403 (invalid key) or a 402 (quota or credits exhausted)
        discards every endpoint that shares its API key.

        Args:
            error (APIStatusError): The 401, 402, 403 or 404 error
                received.
            endpoint (ProviderEndpoint): Endpoint that returned the error.
        """
        if error.status_code == 404:
            self._avoided_endpoints.add(self._endpoint_id(endpoint))
            logger.error(
                "[%s - %s] Model or URL not found. Endpoint avoided.",
                endpoint.api_code,
                endpoint.model,
            )
        if error.status_code in {401, 402, 403}:
            api_code = endpoint.api_code
            for ep in self._endpoints:
                if ep.api_code == api_code:
                    self._avoided_endpoints.add(self._endpoint_id(ep))
                    if error.status_code == 402:
                        msg = "Quota or credit exhausted."
                    else:
                        msg = "Invalid API Key."
                    logger.error(
                        "[%s - %s] %s " "Endpoint avoided.\n%s",
                        ep.api_code,
                        ep.model,
                        msg,
                        error.message,
                    )

    def _is_available(
        self,
        endpoint: ProviderEndpoint,
        endpoints_400: set[tuple[str, str, str]],
        print_log: bool = True,
    ) -> bool:
        """Check whether an endpoint can be used for the next request.

        An endpoint is unavailable if its key is cooling down, it was
        discarded for the run, or it was rejected with a 400 in the
        current call.

        Args:
            endpoint (ProviderEndpoint): Endpoint to check.
            endpoints_400 (set[tuple[str, str, str]]): Endpoints
                rejected with a 400 in the current call.
            print_log (bool, optional): Log a warning when the endpoint
                is unavailable. Defaults to True.

        Returns:
            bool: True if the endpoint can be used.
        """
        if self._cooling_manager.key_in_cooldown(endpoint.api_code):
            if print_log:
                logger.warning(
                    "[%s - %s] is in cooling status. "
                    "Trying next endpoint...",
                    endpoint.api_code,
                    endpoint.model,
                )
            return False

        tuple_to_check = self._endpoint_id(endpoint)
        if (
            tuple_to_check in self._avoided_endpoints
            or tuple_to_check in endpoints_400
        ):
            if print_log:
                logger.warning(
                    "[%s - %s] was avoided. " "Trying next endpoint...",
                    endpoint.api_code,
                    endpoint.model,
                )
            return False
        return True

    def _next_available(
        self, attempt: int, endpoints_400: set[tuple[str, str, str]]
    ) -> ProviderEndpoint | None:
        """Return the next available endpoint after the current one.

        It searches in round-robin order and checks the current endpoint
        last, so it is returned only if it is the only one available.

        Args:
            attempt (int): Index of the current attempt in the loop.
            endpoints_400 (set[tuple[str, str, str]]): Endpoints rejected
                with a 400 in the current call.

        Returns:
            ProviderEndpoint | None: Next usable endpoint, or None if
                there is none.
        """
        n = len(self._endpoints)
        for k in range(1, n + 1):
            ep = self._endpoints[(attempt + k) % n]
            if self._is_available(ep, endpoints_400, print_log=False):
                return ep
        return None

    def _error_handler(
        self,
        endpoint: ProviderEndpoint,
        error: APIError,
        # _endpoints_400: list[ProviderEndpoint],
        endpoints_400: set[tuple[str, str, str]],
    ) -> bool:
        """Log an API error and apply the action for its type.

        A 429 puts the key in cooldown; 401, 403 and 404 discard
        endpoints for the run; a 402 also discards them and marks the
        endpoint as out of quota; a 400 skips the endpoint for the
        current call. Transient errors (5xx, timeouts, connection) are
        only logged, so the caller can retry with backoff.

        Args:
            endpoint (ProviderEndpoint): Endpoint that raised the error.
            error (APIError): Error raised by the OpenAI SDK.
            endpoints_400 (set[tuple[str, str, str]]): Endpoints rejected
                with a 400 in the current call; updated in place.

        Returns:
            bool: True if the error is transient and worth retrying.
        """
        if isinstance(error, OpenAIRateLimitError):
            logger.info(
                "[%s] is going to be added to the cooling list: %s \n%s",
                endpoint.api_code,
                Constants.COOLDOWN_LLM_PATH,
                error.message,
            )
            try:
                retry_after = (
                    error.response.headers.get("retry-after")
                    if error.response
                    else None
                )
                self._cooling_manager.add_cooldown(
                    api_code=endpoint.api_code, retry_after=retry_after
                )
            except (LLMError, OSError, FileUtilsError):
                logger.warning(
                    "[%s] couldn't be added to '%s'. "
                    "Please, check the folder/file permissions",
                    endpoint.api_code,
                    Constants.COOLDOWN_LLM_PATH,
                )
            return False
        # 5xx
        elif isinstance(error, InternalServerError):
            logger.warning(
                "[%s] Server is overloaded or is not responding.\n%s"
                " Trying next endpoint...",
                endpoint.provider,
                error.message,
            )
            return True  # It is a temporary error
        # 401, 403, 404
        elif isinstance(
            error, (AuthenticationError, PermissionDeniedError, NotFoundError)
        ):
            self._disable_endpoint(error, endpoint)
            return False
        # 400
        elif isinstance(error, BadRequestError):
            endpoints_400.add(self._endpoint_id(endpoint))
            logger.warning(
                "[%s] %s: "
                "Request rejected with 400 in this call. "
                "Trying next endpoint... \n%s",
                endpoint.provider,
                error.status_code,
                error.message,
            )
            return False
        elif isinstance(error, APITimeoutError):
            logger.warning(
                "[%s] Api Timeout!!\n%s",
                endpoint.provider,
                error.message,
            )
            return True  # It is a temporary error
        elif isinstance(error, APIConnectionError):
            logger.warning(
                "[%s] %s. " "Trying next endpoint...",
                endpoint.provider,
                error.message,
            )
            return True  # It is a temporary error
        # 402
        elif isinstance(error, APIStatusError) and error.status_code == 402:
            self._disable_endpoint(error, endpoint)
            self._quota_exceeded.add(self._endpoint_id(endpoint))
            return False
        else:
            logger.warning(
                "[%s] %s. Unexpected error. Trying next endpoint...",
                endpoint.provider,
                error.message,
            )
            return False

    def generate(
        self,
        input_prompt: list[ChatMessage],
        res_max_tokens: int = 300,
        stop: list[str] | None = None,
        max_proc_time: float = 120.0,
        max_proc_retries: int = 6,
    ) -> LLMResponse:
        """Send the prompt and return the first valid response.

        On errors, empty answers or truncated answers it moves to the
        next endpoint, for up to `Constants.MAX_ROUNDS_GEN` rounds. A 429
        puts the key in cooldown; a success clears it. Transient errors
        on the only available endpoint trigger a backoff. Truncated
        answers raise `res_max_tokens` by 30%, up to
        `Constants.MAX_TOKENS_LOOP`. Each request timeout is limited by
        the remaining time budget. It stops when no endpoint is
        available, the retry limit is exceeded or the time budget runs
        out. Tokens are accumulated across all attempts.

        Args:
            input_prompt (list[ChatMessage]): Chat messages to send.
            res_max_tokens (int, optional): Initial output token limit.
                Defaults to 300.
            stop (list[str] | None, optional): Stop sequences; only the
                first 4 are sent. Defaults to None.
            max_proc_time (float, optional): Time budget of the call in
                seconds. Defaults to 120.0.
            max_proc_retries (int, optional): Maximum number of retries.
                Defaults to 6.

        Returns:
            LLMResponse: Text, accumulated tokens, total latency, the
                endpoint used and the number of retries.

        Raises:
            RateLimitError: If no endpoint is left and some keys are
                cooling down after a 429.
            QuotaExceededError: If no endpoint is left and some keys ran
                out of quota or credits (402).
            ProviderError: If the request fails for any other reason:
                retry limit, time budget, discarded endpoints or no
                valid response.
            LLMError: If there are no endpoints configured.

        All of them carry the tokens, latency and retries spent, and
        their message gives the reason. SDK exceptions never escape.
        """

        if not self._endpoints:
            raise LLMError(
                "There is a problem with suppliers in the "
                f"{Constants.MODELS_PATH} file. Check the API definitions."
            )

        retries = 0
        total_in_tokens = 0
        total_out_tokens = 0
        start_time = time.perf_counter()
        endpoints_400: set[tuple[str, str, str]] = set()
        transient_failures = 0
        llm_error_msg = "No LLM provider returned a valid response"
        error_type: type[LLMError] = ProviderError

        for attempt in range(len(self._endpoints) * Constants.MAX_ROUNDS_GEN):
            if not any(
                self._is_available(ep, endpoints_400, print_log=False)
                for ep in self._endpoints
            ):
                cooling = any(
                    self._cooling_manager.key_in_cooldown(ep.api_code)
                    for ep in self._endpoints
                    if self._endpoint_id(ep) not in self._avoided_endpoints
                )
                quota = any(
                    self._endpoint_id(ep) in self._quota_exceeded
                    for ep in self._endpoints
                )
                llm_error_msg = "No endpoints available to execute the query."

                if cooling:
                    error_type = RateLimitError
                elif quota:
                    error_type = QuotaExceededError
                else:
                    error_type = ProviderError
                break

            if retries > max_proc_retries:
                llm_error_msg = f"Max process retries reached ({retries})."
                break

            if (time.perf_counter() - start_time) > max_proc_time:
                llm_error_msg = f"Process timeout ({max_proc_time}s)!!"
                break

            endpoint: ProviderEndpoint = self._endpoints[
                attempt % len(self._endpoints)
            ]

            if not self._is_available(endpoint, endpoints_400):
                continue
            try:
                logger.info(
                    "Using: [%s - %s] from %s provider.",
                    endpoint.api_code,
                    endpoint.model,
                    endpoint.provider,
                )

                # ==== Creating the LLM client ====
                # Updating the max time the client has to resolve the query
                remaining = max_proc_time - (time.perf_counter() - start_time)
                timeout = max(1.0, min(self._api_timeout, remaining))
                client = self._create_client(
                    api_key=endpoint.api_key,
                    base_url=endpoint.base_url,
                    timeout=timeout,
                )

                # ==== Getting the response ====
                response = client.chat.completions.create(
                    model=endpoint.model,
                    messages=cast(
                        list[ChatCompletionMessageParam], input_prompt
                    ),
                    stop=(stop[:4] if stop else None),  # OpenAI only admits 4
                    max_tokens=res_max_tokens,
                    extra_body=endpoint.extra_body,
                )
                ic(response.to_json(indent=2))

            # ==========================EXCEPTIONS ==========================
            except APIError as e:
                is_temp_failure: bool = self._error_handler(
                    endpoint=endpoint, error=e, endpoints_400=endpoints_400
                )

                next_avail: ProviderEndpoint | None = self._next_available(
                    attempt, endpoints_400
                )
                # if is_temp_failure and endpoint is next_ep:
                if is_temp_failure and endpoint is next_avail:
                    elapsed_time = time.perf_counter() - start_time
                    self._backoff(
                        failures=transient_failures,
                        elapsed_time=elapsed_time,
                        max_proc_time=max_proc_time,
                    )
                    transient_failures += 1
                retries += 1
                continue
            # ===============================================================

            # ==== Getting the response text ====
            llm_out_msg = (
                response.choices[0].message.content
                if response.choices
                else None
            )

            # ==== There is response.usage ====
            if response.usage:
                total_in_tokens += response.usage.prompt_tokens
                total_out_tokens += response.usage.completion_tokens
                # reasonning tokens already included in completion tokens
                # according to the OpenAI

            # ==== There is output but not response.usage (estimated) ====
            # 1 token is approximately 4 characters.
            elif llm_out_msg:
                msg = response.choices[0].message

                input_len = sum(
                    len(str(msg.get("content") or "")) for msg in input_prompt
                )
                reasoning = (
                    getattr(msg, "reasoning_content", None)
                    or getattr(msg, "reasoning", None)
                    or ""
                )
                total_in_tokens += math.ceil(input_len / 4)
                total_out_tokens += math.ceil(
                    (len(llm_out_msg) + len(reasoning)) / 4
                )

                logger.warning(
                    "[%s - %s] No usage received. Tokens estimated.",
                    endpoint.provider,
                    endpoint.model,
                )

            # ==== Response cut due to max_tokens reached ====
            if (
                response.choices
                and response.choices[0].finish_reason == "length"
            ):
                logger.warning(
                    "[%s - %s - %s] reached its limit. Trying next...",
                    endpoint.provider,
                    endpoint.model,
                    endpoint.api_code,
                )
                retries += 1
                new_max_tokens = int(
                    res_max_tokens * 1.3
                )  # Adding 30% max_tokens
                res_max_tokens = min(new_max_tokens, Constants.MAX_TOKENS_LOOP)
                continue

            # ==== Empty response ====
            if not llm_out_msg:
                logger.warning(
                    "[%s - %s] Not response received. Trying next...",
                    endpoint.provider,
                    endpoint.model,
                )
                retries += 1
                continue

            # ==== Cleanning cooldown file before return ====
            try:
                self._cooling_manager.remove_cooldown(endpoint.api_code)
            except (LLMError, OSError, FileUtilsError, ValueError):
                logger.warning(
                    "[%s] couldn't be removed from '%s'. "
                    "Please, check the folder/file permissions",
                    endpoint.api_code,
                    Constants.COOLDOWN_LLM_PATH,
                )
            return LLMResponse(
                text=llm_out_msg,
                input_tokens=total_in_tokens,
                output_tokens=total_out_tokens,
                total_tokens=total_in_tokens + total_out_tokens,
                latency_ms=(time.perf_counter() - start_time) * 1000,
                api_url=endpoint.base_url,
                model_name=endpoint.model,
                retries=retries,
            )
        raise error_type(
            message=llm_error_msg,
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
            api_timeout=50,
            api_max_retries=0,
            cli_provider_url=args.provider_url,
            cli_model_name=args.model_name,
        )

        task = "Write a function to sum the first 100 numbers."

        input_prompt: list[ChatMessage] = [
            {"role": "system", "content": Constants.SYSTEM_PROMPT},
            {"role": "user", "content": task},
        ]

        stop_seq = ["<end_code>", "</tool_call>", "Observation:"]

        response = my_LLM.generate(
            input_prompt=input_prompt,
            res_max_tokens=300,
            stop=stop_seq,
            max_proc_time=120,
            max_proc_retries=6,
        )
    except Exception as e:
        logger.error(f"{e}. Error getting the LLM response.")
        sys.exit(1)

    # ic(response.text)
    # ic(response.input_tokens)
    # ic(response.output_tokens)
    # ic(response.total_tokens)
    # ic(response.latency_ms)
    # ic(response.retries)
