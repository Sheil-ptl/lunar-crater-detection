"""One place to configure logging, so every script's output looks the same."""

import logging


def setup_logging(level: str = "INFO") -> None:
    """Configure the root logger. Call once, at the start of each script.

    Library code in src/ only calls logging.getLogger(__name__); scripts decide
    how much to show. The module name in each line tells you where it came from.
    """
    logging.basicConfig(
        level=level.upper(),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
        # force=True replaces any handler set earlier (e.g. by a notebook or a
        # library), so calling this always gives the format above.
        force=True,
    )
