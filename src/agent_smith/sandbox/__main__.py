import argparse
import logging
import sys
from typing import Any, Callable, Dict, List, Optional, TextIO

from agent_smith.sandbox.config_loader import (
    SandboxConfigError,
    load_sandbox_config,
)
from agent_smith.sandbox.feedback import DEFAULT_MAX_OUTPUT_CHARS
from agent_smith.sandbox.repl import SandboxREPL
from utils.logger import setup_logging

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    """Build argument parser for the `sandbox` CLI (§V.2.1)."""
    parser = argparse.ArgumentParser(
        prog="sandbox",
        description="Launch the interactive Agent Smith execution sandbox.",
    )
    parser.add_argument(
        "config_file",
        nargs="?",
        default=None,
        help="Path to sandbox configuration JSON (e.g. sandbox_template.json)",
    )
    mcp_group = parser.add_mutually_exclusive_group()
    mcp_group.add_argument(
        "--mcp-stdio",
        dest="mcp_stdio",
        default=None,
        help=(
            "Command to launch an MCP server over stdio "
            "(e.g. 'python mcp_tools_mbpp.py')"
        ),
    )
    mcp_group.add_argument(
        "--mcp-server",
        dest="mcp_server",
        default=None,
        help="URL of a streamable HTTP MCP server",
    )
    parser.add_argument(
        "--max-output-chars",
        dest="max_output_chars",
        type=int,
        default=DEFAULT_MAX_OUTPUT_CHARS,
        help=(
            "Maximum characters before truncating sandbox output "
            f"(default: {DEFAULT_MAX_OUTPUT_CHARS})"
        ),
    )
    return parser


def run_sandbox_cli(
    argv: Optional[List[str]] = None,
    tools: Optional[Dict[str, Callable[..., Any]]] = None,
    input_stream: Optional[TextIO] = None,
    output_stream: Optional[TextIO] = None,
    error_stream: Optional[TextIO] = None,
) -> int:
    """Parse CLI arguments, validate config, and launch interactive REPL."""
    setup_logging()
    parser = build_parser()
    args = parser.parse_args(argv)

    config = load_sandbox_config(args.config_file)
    source = args.config_file if args.config_file else "defaults"

    out = output_stream if output_stream is not None else sys.stdout
    err = error_stream if error_stream is not None else sys.stderr

    logger.info("Sandbox configuration applied (%s):", source)
    logger.info(
        "  Authorized imports: %d pattern(s)", len(config.authorized_imports)
    )
    logger.info(
        "  Allowed directories: %s", ", ".join(config.allowed_directories)
    )
    logger.info("  Max execution time: %ds", config.max_execution_time_seconds)
    logger.info("  Max memory: %d MB", config.max_memory_mb)

    if args.mcp_stdio:
        logger.info("  MCP stdio target: %s", args.mcp_stdio)
    elif args.mcp_server:
        logger.info("  MCP HTTP server: %s", args.mcp_server)

    repl = SandboxREPL(
        config=config,
        tools=tools,
        max_output_chars=args.max_output_chars,
        input_stream=input_stream,
        output_stream=out,
        error_stream=err,
    )
    return repl.run()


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
        logger.error("Error: %s", e)
        sys.exit(1)


if __name__ == "__main__":
    main()
