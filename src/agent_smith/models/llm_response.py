from pydantic import BaseModel


class LLMResponse(BaseModel):
    output_text: str
    input_tokens: int
    output_tokens: int
    total_tokens: int
    request_time_ms: float
    api_url: str
    model_name: str
    retries: int
