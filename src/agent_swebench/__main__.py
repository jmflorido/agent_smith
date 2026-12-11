import sys

from utils.colors import Colors


def main() -> None:
    """Entry point for SWE-bench evaluation (`python -m agent_swebench`)."""
    try:
        print("Agent Smith SWE-bench entry point")
    except KeyboardInterrupt:
        print(
            f"\n{Colors.MAGENTA.value}Agent Smith exiting..."
            f"{Colors.RESET.value}"
        )
        sys.exit(0)
    except SystemExit as e:
        sys.exit(e.code)
    except Exception as e:
        print(
            f"\n{Colors.MAGENTA.value}Error: {e}{Colors.RESET.value}",
            file=sys.stderr,
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
