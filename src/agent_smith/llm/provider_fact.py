import logging
import os

from icecream import ic
from pydantic import SecretStr

from agent_smith.models.llm_errors import LLMError
from agent_smith.models.provider_config import Config, ProviderConfig
from agent_smith.models.provider_endpoint import ProviderEndpoint
from utils.constants import Constants
from utils.files_utils import FilesUtils, FileUtilsError

logger = logging.getLogger(__name__)


class ProviderFactory:
    """Build the LLM endpoints from the providers config and CLI options."""

    def __init__(
        self,
        cli_model_name: str | None = None,
        cli_provider_url: str | None = None,
    ) -> None:
        """Store the CLI filters used to select providers.

        Args:
            cli_model_name (str | None, optional): Model requested from
                the CLI. Defaults to None.
            cli_provider_url (str | None, optional): Provider URL
                requested from the CLI. Defaults to None.
        """

        self._cli_provider_model = cli_model_name
        self._cli_provider_url = cli_provider_url

    def _load_providers(self) -> None:
        """Load and validate the providers config file.

        Raises:
            LLMError: If the file is missing, unreadable or invalid.
        """
        try:
            config = FilesUtils().load_model(
                Constants.MODELS_PATH,
                Config,
                alt_name="LLM providers config",
                raise_on_error=True,
            )
        except FileUtilsError as e:
            raise LLMError from e
        if config is None:
            raise LLMError(
                f"Please, check the providers configuration at "
                f"'{Constants.MODELS_PATH}'."
            )
        self._providers = config.providers

    def _get_providers(self) -> list[ProviderConfig]:
        """Return the configured providers that match the CLI filters.

        Without filters, all providers are returned. With only a model
        name or only a provider URL, the matching ones are kept. With
        both, if no entry matches, a custom provider is built with that
        model and the keys of the first provider with that URL.

        Returns:
            list[ProviderConfig]: Selected providers.

        Raises:
            LLMError: If the config cannot be loaded, no provider matches
                the filters or no custom provider can be built.
        """
        self._load_providers()

        url = (
            self._cli_provider_url.rstrip("/")
            if self._cli_provider_url
            else None
        )
        model = self._cli_provider_model

        if url and model:
            select_providers = [
                provider
                for provider in self._providers
                if provider.base_url == url and provider.model == model
            ]
            if not select_providers:
                logger.warning(
                    "Trying to generate a customized endpoint: [%s - %s]",
                    url,
                    model,
                )
                for provider in self._providers:
                    if provider.base_url == url:
                        select_providers.append(
                            ProviderConfig(
                                provider=provider.provider,
                                base_url=provider.base_url,
                                api_key_env=provider.api_key_env,
                                model=model,
                                extra_body=provider.extra_body,
                            )
                        )
                        break

        elif model:
            select_providers = [
                provider
                for provider in self._providers
                if provider.model == model
            ]
            if not select_providers:
                raise LLMError(f"No provider found for model-name: {model}")

        elif url:
            select_providers = [
                provider
                for provider in self._providers
                if provider.base_url == url
            ]
            if not select_providers:
                raise LLMError(f"No model found for provider-url: {url}")

        else:
            select_providers = self._providers

        if not select_providers:
            raise LLMError(
                f"It was not possible to load endpoints. "
                "Please, check the endpoints definition file at: '"
                f"{Constants.MODELS_PATH}' and provided arguments."
            )
        return select_providers

    def get_endpoints(self) -> list[ProviderEndpoint]:
        """Create one endpoint per API key of each selected provider.

        Keys whose environment variable is not set are skipped with a
        warning.

        Returns:
            list[ProviderEndpoint]: Endpoints ready to use; empty if no
                key is set.

        Raises:
            LLMError: If the config cannot be loaded or no provider
                matches the CLI filters.
        """
        providers_endpoints = []
        select_providers = self._get_providers()

        for provider in select_providers:
            for key in provider.api_key_env:
                provider_key = os.getenv(key)
                if not provider_key or not provider_key.strip():
                    logger.warning(
                        "[%s] has not a valid API Key defined. "
                        "Trying to add the next endpoint...",
                        key,
                    )
                    continue
                providers_endpoints.append(
                    ProviderEndpoint(
                        provider=provider.provider,
                        api_code=key,
                        api_key=SecretStr(provider_key),
                        base_url=provider.base_url,
                        model=provider.model,
                        extra_body=provider.extra_body,
                    )
                )
        return providers_endpoints


if __name__ == "__main__":
    providers = ProviderFactory()._get_providers()
    for provider in providers:
        ic(provider)
