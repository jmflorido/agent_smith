class LLMError(Exception):
    def __init__(
        self,
        message: str = "",
        input_tokens: int = 0,
        output_tokens: int = 0,
        latency_ms: float = 0.0,
            retries: int = 0) -> None:
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens
        self.latency_ms = latency_ms
        self.retries = retries
        super().__init__(message)
