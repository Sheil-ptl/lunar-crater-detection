"""Copy a tile set's train + val tiles to the fast drive named by CRATERS_FAST_DIR.

Training then reads from there automatically (src/craters/tiling/fast_copy.py).
Safe to re-run: tiles already copied are skipped.

Example:
    uv run python scripts/copy_tiles_fast.py --name phase1
"""

import argparse
import logging

from craters.log import setup_logging
from craters.tiling.fast_copy import FAST_DIR_ENV_VAR, copy_for_training, fast_set_dir

logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--name", required=True, help="tile set name, e.g. phase1")
    parser.add_argument(
        "--min-free-gb",
        type=float,
        default=10.0,
        help="refuse if the fast drive would have less than this free afterwards",
    )
    args = parser.parse_args()

    setup_logging()
    target = fast_set_dir(args.name)
    if target is None:
        raise SystemExit(
            f"{FAST_DIR_ENV_VAR} is not set. Point it at a folder on the fast drive, "
            f"e.g.: setx {FAST_DIR_ENV_VAR} C:\\craters_fast (then open a new terminal)."
        )
    copied = copy_for_training(args.name, target.parent.parent, args.min_free_gb)
    logger.info("Done: %s", copied)


if __name__ == "__main__":
    main()
