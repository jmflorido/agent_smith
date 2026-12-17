from typing import Any

from pydantic import BaseModel, Field


class ProviderConfig(BaseModel):
    sdk: str = "openai"
    provider: str = "custom"
    base_url: str
    api_key_env: list[str] = Field(default_factory=lambda: [])
    model: str
    extra_body: dict[str, Any] = Field(default_factory=dict)


class Config(BaseModel):
    providers: list[ProviderConfig]
