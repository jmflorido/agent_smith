import argparse
import logging
import sys
from typing import List, Optional

from src.agent_smith.sandbox.config_loader import (
    SandboxConfigError,
    load_sandbox_config,
)
from src.utils.logger import setup_logging

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    """Build argument parser for the `sandbox` CLI."""
    parser = argparse.ArgumentParser(
        prog="sandbox",
        description="Load and apply Agent Smith sandbox configuration.",
    )
    parser.add_argument(
        "config_file",
        nargs="?",
        default=None,
        help="Path to sandbox configuration JSON (e.g. sandbox_template.json)",
    )
    return parser


def run_sandbox_cli(argv: Optional[List[str]] = None) -> int:
    """Parse CLI arguments, validate the config with Pydantic, and apply it."""
    parser = build_parser()
    args = parser.parse_args(argv)

    config = load_sandbox_config(args.config_file)
    source = args.config_file if args.config_file else "defaults"

    logger.info("Sandbox configuration applied (%s):", source)
    logger.info(
        "  Authorized imports: %d pattern(s)",
        len(config.authorized_imports),
    )
    logger.info(
        "  Allowed directories: %s",
        ", ".join(config.allowed_directories),
    )
    logger.info(
        "  Max execution time: %ss",
        config.max_execution_time_seconds,
    )
    logger.info("  Max memory: %s MB", config.max_memory_mb)
    return 0


def main() -> None:
    """Entry point for the sandbox CLI (`sandbox`)."""
    setup_logging()
    try:
        exit_code = run_sandbox_cli()
        sys.exit(exit_code)
    except KeyboardInterrupt:
        logger.warning("Agent Smith exiting...")
        sys.exit(0)
    except SandboxConfigError as e:
        logger.error("Error: %s", e)
        sys.exit(1)
    except SystemExit as e:
        sys.exit(e.code)
    except Exception as e:
        logger.critical("Error: %s", e)
        sys.exit(1)


if __name__ == "__main__":
    main()
