from pydantic import BaseModel


class LLMResponse(BaseModel):
    text: str
    input_tokens: int
    output_tokens: int
    total_tokens: int
    latency_ms: float
    api_url: str
    model_name: str
    retries: int
