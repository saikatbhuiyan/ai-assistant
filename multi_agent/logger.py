"""
The logger the multi-agent system writes to.

Modules only log. The program that runs them calls setup_logging() once, so
importing a module, for example in a test, doesn't change how logs are shown.
"""

import logging

logger = logging.getLogger("agent")


def setup_logging(level=logging.INFO):
    """Shows log lines as: 2026-12-04 10:15:02,118 | INFO | LLM reply in 2.3s"""

    # Other libraries, such as the HTTP client, only show warnings and errors.
    # At INFO, it would log every request a second time
    logging.basicConfig(
        level=logging.WARNING,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    logger.setLevel(level)
