from pydantic import BaseModel


class LLMResponse(BaseModel):
    """Valid answer returned by an LLM provider, with its usage metrics.

    Token counts and latency include every attempt made before getting
    this answer, not only the successful one.

    Attributes:
        text (str): Generated answer.
        input_tokens (int): Prompt tokens consumed across all attempts.
        output_tokens (int): Completion tokens consumed across all
            attempts.
        total_tokens (int): Sum of input and output tokens.
        latency_ms (float): Total time spent, in milliseconds.
        api_url (str): Base URL of the endpoint that answered.
        model_name (str): Model that produced the answer.
        retries (int): Failed attempts before the successful one.
    """

    text: str
    input_tokens: int
    output_tokens: int
    total_tokens: int
    latency_ms: float
    api_url: str
    model_name: str
    retries: int
