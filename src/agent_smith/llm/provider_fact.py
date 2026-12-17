import os
import logging

from icecream import ic

from agent_smith.models.llm_errors import LLMError
from agent_smith.models.provider_config import Config, ProviderConfig
from agent_smith.models.provider_endpoint import ProviderEndpoint
from utils.constants import Constants
from utils.files_utils import FilesUtils, FileUtilsError

logger = logging.getLogger(__name__)


class ProviderFactory:

    def __init__(
        self,
        cli_model_name: str | None = None,
            cli_provider_url: str | None = None) -> None:

        self._cli_model_name = cli_model_name
        self._cli_provider_url = cli_provider_url

    def _load_providers(self) -> None:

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

        self._load_providers()

        if not self._cli_model_name and not self._cli_provider_url:
            select_providers = self._providers

        elif self._cli_model_name and not self._cli_provider_url:
            select_providers = [
                provider
                for provider in self._providers
                if provider.model == self._cli_model_name
            ]

        elif self._cli_provider_url and not self._cli_model_name:
            select_providers = [
                provider
                for provider in self._providers
                if provider.base_url == self._cli_provider_url
            ]

        else:
            select_providers = [
                provider
                for provider in self._providers
                if provider.base_url == self._cli_provider_url
                and provider.model == self._cli_model_name
            ]
        if not select_providers:
            raise LLMError(
                f"The combination of model-name and "
                "provider-url does not exist in the "
                f"{Constants.MODELS_PATH}."
            )
        return select_providers

    def _get_endpoints(self) -> list[ProviderEndpoint]:

        providers_endpoints = []
        select_providers = self._get_providers()

        for provider in select_providers:
            for key in provider.api_key_env:
                provider_key = os.getenv(key)
                if provider_key is None:
                    logger.warning(
                        "[%s] has not a valid API Key defined. "
                        "Trying to add the next endpoint...",
                        key
                    )
                    continue
                providers_endpoints.append(
                    ProviderEndpoint(
                        provider=provider.provider,
                        api_code=key,
                        api_key=os.getenv(key),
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
