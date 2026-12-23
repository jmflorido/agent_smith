from typing import Any

from pydantic import BaseModel, SecretStr


class ProviderEndpoint(BaseModel):
    """Ready-to-use combination of a provider, a model and one API key.

    Built from a `ProviderConfig`, one per entry in its `api_key_env`.

    Attributes:
        provider (str): Provider label used in logs.
        api_code (str): Name of the environment variable holding the
            key; also identifies the key in the cooldown file.
        api_key (SecretStr): API key value read from the environment,
            masked when printed or logged.
        base_url (str): Base URL of the OpenAI-compatible API.
        model (str): Model identifier sent to the API.
        extra_body (dict[str, Any]): Provider-specific request fields.
    """

    provider: str
    api_code: str
    api_key: SecretStr
    base_url: str
    model: str
    extra_body: dict[str, Any]
