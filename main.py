import logging

from utils.logger import setup_logging

logger = logging.getLogger(__name__)


def main() -> None:
    setup_logging()
    logger.info("Hello from agent-smith!")


if __name__ == "__main__":
    main()
