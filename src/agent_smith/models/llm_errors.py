class LLMError(Exception):
    """Raised when the LLM layer fails to produce a valid response.

    Besides the message, it carries the resources spent before failing,
    so callers can still record them in the step metrics. Errors not
    related to a request (config or cache problems) keep them at 0.
    """

    def __init__(
        self,
        message: str = "",
        input_tokens: int = 0,
        output_tokens: int = 0,
        latency_ms: float = 0.0,
        retries: int = 0,
    ) -> None:
        """Store the error message and the metrics of the failed call.

        Args:
            message (str, optional): Error description. Defaults to "".
            input_tokens (int, optional): Prompt tokens consumed across
                all attempts. Defaults to 0.
            output_tokens (int, optional): Completion tokens consumed
                across all attempts. Defaults to 0.
            latency_ms (float, optional): Total time spent, in
                milliseconds. Defaults to 0.0.
            retries (int, optional): Number of failed attempts.
                Defaults to 0.
        """
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens
        self.latency_ms = latency_ms
        self.retries = retries
        super().__init__(message)


class RateLimitError(LLMError):
    """Raised when no endpoint is left and some keys are cooling down.

    It is transient: the keys become usable again after their cooldown.
    """


class QuotaExceededError(LLMError):
    """Raised when no endpoint is left and some keys ran out of quota.

    Waiting does not fix it: the account needs more credits or quota.
    """


class ProviderError(LLMError):
    """Raised when the call fails for any other provider reason.

    Covers server errors, timeouts, connection problems, rejected or
    empty responses, discarded endpoints and the retry or time limits.
    """
