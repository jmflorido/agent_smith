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
    """Track rate-limited API keys in a JSON file shared across runs.

    Each entry maps an API key name to the date until which it is cooling
    down and its count of consecutive failures, used for exponential
    backoff.
    """

    def __init__(self) -> None:
        """Initialize the file helper used to read and write cooldowns."""
        self._file_manager = FilesUtils()

    def retry_after_seconds(self, error: RateLimitError) -> float | None:
        """Return the wait time from the `retry-after` header.

        Accepts both seconds and HTTP-date values. The result is clamped
        between 1 second and `Constants.MAX_COOLDOWN_S`.

        Args:
            error (RateLimitError): The 429 error returned by the provider.

        Returns:
            float | None: Seconds to wait, or None if the header is
                missing or invalid.
        """
        if error.response is None:
            return None
        value = error.response.headers.get("retry-after")
        if value is None:
            return None
        try:
            seconds = float(value)
        except ValueError:
            try:
                date = parsedate_to_datetime(value)
                if date.tzinfo is None:
                    date = date.replace(tzinfo=timezone.utc)
            except (TypeError, ValueError):
                return None
            seconds = (date - datetime.now(timezone.utc)).total_seconds()
        return min(max(seconds, 1.0), Constants.MAX_COOLDOWN_S)

    def create_cooldown_file(self) -> None:
        """Create an empty cooldown file and its folder if missing.

        Raises:
            LLMError: If the folder or the file cannot be created.
        """
        try:
            if not Path(Constants.COOLDOWN_LLM_PATH).exists():
                Path(Constants.COOLDOWN_LLM_PATH).parent.mkdir(
                    parents=True, exist_ok=True
                )
                empty_dict: dict[str, dict[str, str]] = {}
                self._file_manager.write_results(
                    results=empty_dict,
                    output_path=Path(Constants.COOLDOWN_LLM_PATH),
                    raise_on_error=True,
                )
        except (OSError, FileUtilsError) as e:
            raise LLMError(
                f"The {Path(Constants.COOLDOWN_LLM_PATH)} file "
                "couldn't be created to handle the APIs cooldown. "
                "Please, check the folder permissions."
            ) from e

    def remove_cooldown(self, api_code: str) -> None:
        """Remove a key's entry, resetting its failure count.

        Call it after a successful response. The file is only rewritten
        if the key had an entry.

        Args:
            api_code (str): Environment variable name of the API key.

        Raises:
            LLMError: If the file has an invalid structure or cannot be
                written.
        """
        if not Path(Constants.COOLDOWN_LLM_PATH).exists():
            return
        try:
            cooldowning = self._file_manager.open_files(
                path=Constants.COOLDOWN_LLM_PATH,
                is_json=True,
            )
            if not cooldowning:
                return
            if not isinstance(cooldowning, dict):
                raise LLMError(
                    "Invalid structure for cooldown file: "
                    f"{Constants.COOLDOWN_LLM_PATH}"
                )

            removed = cooldowning.pop(api_code, None)

            if removed is not None:
                self._file_manager.write_results(
                    results=cooldowning,
                    output_path=Constants.COOLDOWN_LLM_PATH,
                    atomic=True,
                    raise_on_error=True,
                )

        except (OSError, FileUtilsError) as e:
            raise LLMError(
                f"The cooling file {Constants.COOLDOWN_LLM_PATH} couldn't be "
                f"updated. \n{e}"
            ) from e

    def add_cooldown(self, api_code: str, error: RateLimitError) -> None:
        """Put a key in cooldown after a rate-limit error.

        Uses the `retry-after` header when present; otherwise doubles
        `Constants.DEFAULT_COOLDOWN_S` for each consecutive failure, up
        to `Constants.MAX_COOLDOWN_S`. Missing or corrupt entries start
        from zero failures.

        Args:
            api_code (str): Environment variable name of the API key.
            error (RateLimitError): The 429 error returned by the provider.

        Raises:
            LLMError: If the file has an invalid structure or cannot be
                read or written.
        """
        try:
            self.create_cooldown_file()

            cooldowning = self._file_manager.open_files(
                path=Constants.COOLDOWN_LLM_PATH,
                is_json=True,
                raise_on_error=True,
            )
            if not isinstance(cooldowning, dict):
                raise LLMError(
                    f"Invalid structure '{api_code}' in cooldown file: "
                    f"'{Constants.COOLDOWN_LLM_PATH}'"
                )

            entry = cooldowning.get(api_code)
            failures = (
                entry.get("failures", 0) if isinstance(entry, dict) else 0
            )

            cooldown_sec = self.retry_after_seconds(error)

            seconds_to_add = (
                cooldown_sec
                if cooldown_sec is not None
                else min(
                    Constants.DEFAULT_COOLDOWN_S * 2**failures,
                    Constants.MAX_COOLDOWN_S,
                )
            )

            cooldown_to = (datetime.now(timezone.utc)
                           + timedelta(seconds=seconds_to_add))

            cooldowning[api_code] = {
                "until": cooldown_to.isoformat(),
                "failures": failures + 1,
            }

            self._file_manager.write_results(
                results=cooldowning,
                output_path=Constants.COOLDOWN_LLM_PATH,
                atomic=True,
                raise_on_error=True,
            )
        except (OSError, FileUtilsError) as e:
            raise LLMError(
                f"Could not update cooldown for '{api_code}' "
                f"in '{Constants.COOLDOWN_LLM_PATH}': {e}"
            ) from e

    def key_in_cooldown(self, api_code: str) -> bool:
        """Check whether a key is still cooling down.

        Never raises: an unreadable file or a corrupt entry is logged as
        a warning and treated as not in cooldown.

        Args:
            api_code (str): Environment variable name of the API key.

        Returns:
            bool: True if the key's cooldown date is in the future.
        """
        if not Path(Constants.COOLDOWN_LLM_PATH).exists():
            return False

        try:
            cooldowning = self._file_manager.open_files(
                path=Constants.COOLDOWN_LLM_PATH,
                is_json=True,
                raise_on_error=True,
            )
        except (OSError, FileUtilsError) as e:
            logger.warning(
                "The cooldown file '%s' couldn't be read. \n%s",
                Constants.COOLDOWN_LLM_PATH,
                e,
            )
            return False

        if not isinstance(cooldowning, dict):
            logger.warning(
                "The cooldown file '%s' has not the right "
                "structure (json - dict).",
                Constants.COOLDOWN_LLM_PATH,
            )
            return False

        info = cooldowning.get(api_code)
        if info is None:
            return False
        if not isinstance(info, dict):
            logger.warning(
                "The cooldown file '%s' has not the right "
                "structure (json - dict).",
                Constants.COOLDOWN_LLM_PATH,
            )
            return False

        now = datetime.now(timezone.utc)
        try:
            cooldown_to = datetime.fromisoformat(info.get("until", ""))
        except (TypeError, ValueError):
            logger.warning(
                "[%s] 'Until' value has not the right datetime format in "
                "the cooldown file '%s'",
                api_code,
                Constants.COOLDOWN_LLM_PATH,
            )
            return False
        return cooldown_to > now
