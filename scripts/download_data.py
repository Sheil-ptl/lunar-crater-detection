"""Download raw datasets into $CRATERS_DATA_DIR/raw/ and verify checksums.

Example:
    uv run python scripts/download_data.py --datasets robbins
"""

import argparse

from craters.data.download import DATASETS, download
from craters.log import setup_logging


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--datasets", nargs="+", required=True, choices=sorted(DATASETS))
    args = parser.parse_args()

    setup_logging()
    for name in args.datasets:
        download(name)


if __name__ == "__main__":
    main()
