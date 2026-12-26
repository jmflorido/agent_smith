import json
import logging
import tempfile
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from utils.constants import Constants

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


class FileUtilsError(ValueError):
    """Raised when file validation, reading, or model loading fails."""


class FilesUtils:
    """Provides centralized file reading, Pydantic loading, and writing."""

    def _handle_error(
        self,
        message: str,
        raise_on_error: bool,
        cause: Exception | None = None,
    ) -> None:
        """Log an error message and optionally raise FileUtilsError."""
        logger.error("%s", message)
        if raise_on_error:
            if cause is not None:
                raise FileUtilsError(message) from cause
            raise FileUtilsError(message)

    def _resolve_input_path(
        self,
        path: str | Path,
        fallback_dir: str | Path | None = None,
    ) -> Path:
        """Resolve an input path, falling back to `fallback_dir` if needed."""
        file_path = Path(path)
        if not file_path.exists() and fallback_dir is not None:
            alt_path = Path(fallback_dir) / file_path
            if alt_path.exists():
                return alt_path
        return file_path

    def open_files(
        self,
        path: str | Path,
        alt_name: str = "",
        is_json: bool | None = None,
        fallback_dir: str | Path | None = None,
        raise_on_error: bool = False,
    ) -> Any | None:
        """Validate and load content from a specified file path.

        Args:
            path: Path to the file to check and read.
            alt_name: Human-readable description of the file type for logging.
            is_json: Explicit flag indicating whether the file must be JSON.
            fallback_dir: Optional directory to check if `path` is not found.
            raise_on_error: If True, raise `FileUtilsError` instead of
                returning None.

        Returns:
            Parsed JSON dict/list or text content if accessible, or None on
            error (when `raise_on_error` is False).
        """
        file_path = self._resolve_input_path(path, fallback_dir=fallback_dir)
        file_name = alt_name if alt_name else file_path.name
        ext = file_path.suffix.lower()

        try:
            must_be_json = is_json is True or (
                is_json is None
                and bool(alt_name)
                and ext != Constants.JSON_EXT
            )

            if must_be_json and ext != Constants.JSON_EXT:
                self._handle_error(
                    f"The {file_name} file does not have the correct "
                    f"extension (JSON): '{path}'",
                    raise_on_error,
                )
                return None

            if not file_path.exists():
                self._handle_error(
                    f"{file_name.capitalize()} file not found: '{path}'",
                    raise_on_error,
                )
                return None

            if not file_path.is_file():
                self._handle_error(
                    f"{file_name.capitalize()} path is not a file: "
                    f"'{file_path}'",
                    raise_on_error,
                )
                return None

            if ext == Constants.JSON_EXT or is_json is True:
                with open(file_path, "r", encoding="utf-8") as f:
                    return json.load(f)

            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                return f.read()

        except json.JSONDecodeError as ex:
            self._handle_error(
                f"Invalid JSON syntax in {file_name} ('{file_path}', "
                f"line {ex.lineno}, column {ex.colno}): {ex.msg}",
                raise_on_error,
                cause=ex,
            )
            return None
        except (
            FileNotFoundError,
            FileExistsError,
            PermissionError,
            IOError,
            OSError,
        ) as e:
            self._handle_error(
                f"Could not read {file_name} '{file_path}': "
                f"{getattr(e, 'strerror', str(e))}",
                raise_on_error,
                cause=e,
            )
            return None
        except FileUtilsError:
            raise
        except ValueError as e:
            self._handle_error(str(e), raise_on_error, cause=e)
            return None

    def load_model(
        self,
        path: str | Path,
        model_cls: type[T],
        alt_name: str = "",
        fallback_dir: str | Path | None = None,
        raise_on_error: bool = False,
    ) -> T | None:
        """Read a JSON file and validate it into a Pydantic model instance.

        Args:
            path: Path to the JSON file (e.g., task.json, solution.json,
                sandbox_template.json).
            model_cls: Target Pydantic BaseModel subclass to validate against.
            alt_name: Human-readable description of the file type for logging.
            fallback_dir: Optional directory to check if `path` is not found.
            raise_on_error: If True, raise `FileUtilsError` instead of
                returning None.

        Returns:
            Validated instance of ``model_cls``, or None if reading or
            validation fails (when `raise_on_error` is False).
        """
        file_path = self._resolve_input_path(path, fallback_dir=fallback_dir)
        file_name = alt_name if alt_name else file_path.name
        data = self.open_files(
            file_path,
            alt_name=alt_name,
            is_json=True,
            raise_on_error=raise_on_error,
        )
        if data is None:
            return None

        if not isinstance(data, dict):
            self._handle_error(
                f"Invalid {file_name} in '{file_path}': "
                "expected a JSON object at top level.",
                raise_on_error,
            )
            return None

        try:
            return model_cls.model_validate(data)
        except ValidationError as exc:
            details = "\n".join(
                f"  - {'.'.join(str(p) for p in err.get('loc', ()))}: "
                f"{err.get('msg', 'validation error')}"
                for err in exc.errors()
            )
            self._handle_error(
                f"Invalid {file_name} in '{file_path}' "
                f"({model_cls.__name__}):\n{details}",
                raise_on_error,
                cause=exc,
            )
            return None

    def write_results(
        self,
        results: Any,
        output_path: str | Path,
        indent: int = Constants.DEFAULT_JSON_INDENT,
        atomic: bool = False,
        raise_on_error: bool = False,
    ) -> None:
        """Write Pydantic models, JSON structures, or text results to a file.

        Args:
            results: Data, Pydantic model, or text string to serialize.
            output_path: Destination path for the output file.
            indent: JSON indentation level (default: 2).
            atomic: If True, write to a temporary file and atomically replace
                the destination so interrupted writes keep the original intact.
            raise_on_error: If True, raise `FileUtilsError` on failure.
        """
        try:
            output = self.get_secure_output_path(
                output_path, raise_on_error=raise_on_error
            )
            if not output:
                return

            ext = output.suffix.lower()
            if isinstance(results, str) and ext != Constants.JSON_EXT:
                content = results
            else:
                if isinstance(results, BaseModel):
                    data: Any = results.model_dump(mode="json")
                elif isinstance(results, list):
                    data = [
                        (
                            item.model_dump(mode="json")
                            if isinstance(item, BaseModel)
                            else item
                        )
                        for item in results
                    ]
                elif isinstance(results, dict):
                    data = {
                        k: (
                            v.model_dump(mode="json")
                            if isinstance(v, BaseModel)
                            else v
                        )
                        for k, v in results.items()
                    }
                else:
                    data = results

                content = (
                    json.dumps(data, indent=indent, ensure_ascii=False) + "\n"
                )

            if atomic:
                tmp_path = output.with_suffix(f"{output.suffix}.tmp")
                with open(tmp_path, "w", encoding="utf-8") as f:
                    f.write(content)
                tmp_path.replace(output)
            else:
                with open(output, "w", encoding="utf-8") as f:
                    f.write(content)

        except FileUtilsError:
            raise
        except (
            FileNotFoundError,
            FileExistsError,
            PermissionError,
            IOError,
            OSError,
            TypeError,
        ) as e:
            self._handle_error(
                f"Could not write file '{output_path}': "
                f"{getattr(e, 'strerror', str(e))}",
                raise_on_error,
                cause=e,
            )

    def get_secure_output_path(
        self,
        path: str | Path,
        raise_on_error: bool = False,
    ) -> Path | None:
        """Validate and resolve an output path.

        Args:
            path: Relative or absolute path for the intended output file.
            raise_on_error: If True, raise `FileUtilsError` if invalid.

        Returns:
            Resolved Path object pointing to the output destination, or
            None if invalid (when `raise_on_error` is False).
        """
        try:
            root_path = Path(".").resolve()
            final_path = Path(path).resolve()
            temp_dir = Path(tempfile.gettempdir()).resolve()

            try:
                is_safe = (
                    final_path.is_relative_to(root_path)
                    or final_path.is_relative_to(root_path.parent)
                    or final_path.is_relative_to(temp_dir)
                )
            except AttributeError:
                is_safe = True

            if not is_safe:
                raise PermissionError(
                    f"Access denied: The path '{final_path}' is outside "
                    "the project directory."
                )

            output_dir = final_path.parent
            output_dir.mkdir(parents=True, exist_ok=True)

            if final_path.suffix.lower() not in Constants.ALLOWED_OUTPUT_EXTS:
                self._handle_error(
                    "The output file does not have a supported extension "
                    f"{Constants.ALLOWED_OUTPUT_EXTS}: '{path}'",
                    raise_on_error,
                )
                return None

            return final_path
        except FileUtilsError:
            raise
        except Exception as e:
            self._handle_error(
                f"Invalid output path '{path}': {e}",
                raise_on_error,
                cause=e,
            )
            return None
