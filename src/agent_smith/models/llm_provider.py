from typing import Any

from pydantic import BaseModel


class LLMProvider(BaseModel):
    sdk: str
    provider: str
    base_url: str
    api_key_env: str
    model: str
    extra_body: dict[str, Any]


class Config(BaseModel):
    providers: list[LLMProvider]
