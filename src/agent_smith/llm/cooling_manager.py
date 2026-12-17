import logging
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from openai import RateLimitError

from agent_smith.models.llm_errors import LLMError
from utils.constants import Constants
from utils.files_utils import FilesUtils, FileUtilsError

logger = logging.getLogger(__name__)


class CoolingManager:

    def __init__(self) -> None:
        self._file_manager = FilesUtils()

    def retry_after_seconds(self, error: RateLimitError) -> float | None:
        value = error.response.headers.get("retry-after")
        if value is None:
            return None
        try:
            seconds = float(value)
        except ValueError:
            try:
                date = parsedate_to_datetime(value)
            except (TypeError, ValueError):
                return None
            seconds = (date - datetime.now(timezone.utc)).total_seconds()
        return min(max(seconds, 1.0), Constants.MAX_COOLDOWN_S)

    def _create_cooldown_file(self) -> None:
        try:
            if not Path(Constants.COOLDOWN_LLM_PATH).exists():
                Path(Constants.COOLDOWN_LLM_PATH).parent.mkdir(
                    parents=True, exist_ok=True
                )
                empty_dict: dict[str, str] = {}
                self._file_manager.write_results(
                    results=empty_dict,
                    output_path=Path(Constants.COOLDOWN_LLM_PATH),
                    raise_on_error=True,
                )
        except (OSError, FileUtilsError) as e:
            logger.error(
                f"The {Path(Constants.COOLDOWN_LLM_PATH)} file"
                "couldn't be created to handle the APIs cooldown. "
                "Please, check the folder permissions."
            )
            raise OSError(e)

    def _remove_cooldown(self) -> None:
        if not Path(Constants.COOLDOWN_LLM_PATH).exists():
            return
        try:
            cooldowning = self._file_manager.open_files(
                path=Constants.COOLDOWN_LLM_PATH,
                is_json=True,
            )
            if not cooldowning:
                return

            to_delete_keys = []

            now = datetime.now()

            for api_name, cool_date in cooldowning.items():
                cool_date_dt = datetime.fromisoformat(cool_date)
                if now >= cool_date_dt:
                    to_delete_keys.append(api_name)

            if to_delete_keys:
                for api_name in to_delete_keys:
                    cooldowning.pop(api_name, None)

                self._file_manager.write_results(
                    results=cooldowning,
                    output_path=Constants.COOLDOWN_LLM_PATH,
                    atomic=True,
                    raise_on_error=True,
                )
        except ValueError as e:
            raise LLMError(
                 f"Invalid date in cooldown file "
                 f"'{Constants.COOLDOWN_LLM_PATH}': {e}"
            ) from e

    def _add_cooldown(self, api_name: str) -> None:
        self._create_cooldown_file()
        cool_down_to = datetime.now() + timedelta(
            seconds=Constants.DEFAULT_COOLDOWN_S)

        cooldowning = self._file_manager.open_files(
            path=Constants.COOLDOWN_LLM_PATH, is_json=True, raise_on_error=True
        )
        if not isinstance(cooldowning, dict):
            raise LLMError(
                f"Invalid cooldown file: {Constants.COOLDOWN_LLM_PATH}"
            )

        cooldowning[api_name] = str(cool_down_to)

        self._file_manager.write_results(
            results=cooldowning,
            output_path=Constants.COOLDOWN_LLM_PATH,
            atomic=True,
            raise_on_error=True,
        )

    def _key_in_cooldown(self, api_name: str) -> bool:
        if not Path(Constants.COOLDOWN_LLM_PATH).exists():
            return False

        # cooldowning = self._files.open_files(
        cooldowning = self._file_manager.open_files(
            path=Constants.COOLDOWN_LLM_PATH, is_json=True, raise_on_error=True
        )
        if not isinstance(cooldowning, dict):
            logger.warning(
                "Ignoring invalid cooldown file: %s",
                Constants.COOLDOWN_LLM_PATH,
            )
            return False
        for api in cooldowning.keys():
            if api == api_name:
                return True

        return False
