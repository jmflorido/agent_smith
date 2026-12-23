from typing import Any

from pydantic import BaseModel, Field


class ProviderConfig(BaseModel):
    """One provider entry of `configs/models.json`.

    Attributes:
        sdk (str): Client SDK to use. Defaults to "openai".
        provider (str): Provider label used in logs. Defaults to
            "custom".
        base_url (str): Base URL of the OpenAI-compatible API.
        api_key_env (list[str]): Names of the environment variables
            holding the API keys; one endpoint is built per key.
        model (str): Model identifier sent to the API.
        extra_body (dict[str, Any]): Provider-specific request fields,
            such as reasoning settings.
    """

    sdk: str = "openai"
    provider: str = "custom"
    base_url: str
    api_key_env: list[str] = Field(default_factory=list)
    model: str
    extra_body: dict[str, Any] = Field(default_factory=dict)


class Config(BaseModel):
    """Root of the providers config file, listing providers in order."""

    providers: list[ProviderConfig]
