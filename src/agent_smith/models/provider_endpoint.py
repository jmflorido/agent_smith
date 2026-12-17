from typing import Any

from pydantic import BaseModel


class ProviderEndpoint(BaseModel):
    provider: str
    api_code: str
    api_key: str | None
    base_url: str
    model: str
    extra_body: dict[str, Any]
