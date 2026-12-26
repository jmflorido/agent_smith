import logging
import sys

from utils.logger import setup_logging

logger = logging.getLogger(__name__)


def main() -> None:
    """Entry point for Agent Smith evaluation (`python -m agent_smith`)."""
    setup_logging()
    try:
        logger.info("Agent Smith entry point")
    except KeyboardInterrupt:
        logger.warning("Agent Smith exiting...")
        sys.exit(0)
    except SystemExit as e:
        sys.exit(e.code)
    except Exception as e:
        logger.error("Error: %s", e)
        sys.exit(1)


if __name__ == "__main__":
    main()
