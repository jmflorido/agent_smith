import sys

from src.utils.colors import Colors


def main() -> None:
    try:
        print("this is the main")
    except KeyboardInterrupt:
        print(f"\n{Colors.MAGENTA.value}Agent Smith exiting...{Colors.RESET.value}")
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
