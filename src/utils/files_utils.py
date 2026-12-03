import json
import logging
import pickle
import tempfile
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


class FilesUtils:
    """Provides centralized file reading, validation, and writing methods."""

    def open_files(
        self,
        path: str | Path,
        alt_name: str = "",
        mode: str = "r",
        is_json: bool | None = None,
    ) -> Any | None:
        """Validate and load content from a specified file path.

        Args:
            path: Path to the file to check and read.
            alt_name: Human-readable description of the file type for logging.
            mode: Read mode ('r' for text, 'rb' for binary).
            is_json: Explicit flag indicating whether the file must be JSON.

        Returns:
            Parsed JSON or file content if accessible, or None on error.
        """
        try:
            file_path = Path(path)
            file_name = alt_name if len(alt_name) > 0 else file_path.name
            ext = file_path.suffix

            must_be_json = is_json is True or (
                is_json is None
                and len(alt_name) > 0
                and ext != ".json"
                and ext not in (".pkl", ".pickle")
            )

            if must_be_json and ext != ".json":
                logger.error(
                    f"The {file_name} file does not have the correct "
                    "extension (JSON). Please, check it and try again:"
                    " %r",
                    str(path),
                )
                return None

            if not file_path.exists():
                logger.error(
                    f"The {file_name.capitalize()} "
                    "file was not found: %r",
                    str(path),
                )
                return None

            if ext == ".json" or is_json is True:
                with open(file_path, "r", encoding="utf-8") as f:
                    file_def = json.load(f)
                return file_def
            elif ext in (".pkl", ".pickle"):
                with open(file_path, "rb") as f:
                    return pickle.load(f)
            elif mode == "rb":
                with open(file_path, "rb") as f:
                    return f.read()
            else:
                with open(
                    file_path, "r", encoding="utf-8", errors="ignore"
                ) as f:
                    return f.read()

        except json.JSONDecodeError as ex:
            logger.error(f"There was an error with the {file_name} file: {ex}")
            return None
        except (
            FileNotFoundError,
            FileExistsError,
            PermissionError,
            IOError,
            OSError,
        ) as e:
            logger.error(
                f"Error: Something is wrong with the file {path},"
                f"'{getattr(e, 'strerror', str(e))}', please, check and "
                "try again"
            )
            return None
        except ValueError as e:
            logger.error(f"{e}")
            return None

    def write_results(
        self,
        results: Any,
        output_path: str | Path,
    ) -> None:
        """Write function call results, indexes, or models to a file.

        Args:
            results: Data, model, or structured object to serialize.
            output_path: Destination path for the output file.
        """
        try:
            output = self.get_secure_output_path(output_path)
            if not output:
                return

            ext = output.suffix
            if ext in (".pkl", ".pickle"):
                with open(output, "wb") as f:
                    pickle.dump(results, f)
            elif isinstance(results, bytes):
                with open(output, "wb") as f:
                    f.write(results)
            elif isinstance(results, str) and ext != ".json":
                with open(output, "w", encoding="utf-8") as f:
                    f.write(results)
            else:
                if hasattr(results, "model_dump"):
                    data = results.model_dump()
                elif isinstance(results, list):
                    data = [
                        item.model_dump()
                        if hasattr(item, "model_dump")
                        else item
                        for item in results
                    ]
                elif isinstance(results, dict):
                    data = {
                        k: v.model_dump()
                        if hasattr(v, "model_dump")
                        else v
                        for k, v in results.items()
                    }
                else:
                    data = results

                json_str = json.dumps(data, indent=2, ensure_ascii=False)

                with open(output, "w", encoding="utf-8") as f:
                    f.write(json_str)
                    f.write("\n")

        except (
            FileNotFoundError,
            FileExistsError,
            PermissionError,
            IOError,
            OSError,
        ) as e:
            logger.error(
                f"Error: Something is wrong with the file {output_path}, "
                f"'{getattr(e, 'strerror', str(e))}', please, check and "
                "try again"
            )

    def get_secure_output_path(
        self,
        path: str | Path,
    ) -> Path | None:
        """Validate and resolve an output path.

        Args:
            path: Relative or absolute path for the intended output file.

        Returns:
            Resolved Path object pointing to the output destination, or
            None if invalid.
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

            allowed_exts = (".json", ".pkl", ".pickle", ".txt", ".npy")
            if final_path.suffix not in allowed_exts:
                logger.error(
                    "The output file does not have the correct "
                    "extension (JSON). Please, check it and try again: %r",
                    str(path),
                )
                return None

            return final_path
        except Exception as e:
            logger.error(f"Invalid output path {str(path)!r}: {e}")
            return None
