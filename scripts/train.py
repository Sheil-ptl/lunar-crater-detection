"""Train a detection model from a config file; outputs go to results/<run_id>/.

Examples:
    # Quick check that training works (300 + 100 tiles, a few minutes):
    uv run python scripts/train.py --config configs/phase1_yolo_debug.yaml
    # Full Phase 1 training:
    uv run python scripts/train.py --config configs/phase1_yolo.yaml
    # Same, logging to Weights & Biases (needs `uv run wandb login` once):
    uv run python scripts/train.py --config configs/phase1_yolo.yaml --tracking wandb
    # Carry on an interrupted run from its last saved epoch:
    uv run python scripts/train.py --resume results/<run_id>
"""

import argparse
from pathlib import Path

from craters.config import load_config
from craters.log import setup_logging
from craters.models.yolo.train import resume_yolo, train_yolo


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    start = parser.add_mutually_exclusive_group(required=True)
    start.add_argument("--config", type=Path, help="start a new run from this config")
    start.add_argument("--resume", type=Path, metavar="RUN_DIR", help="continue this run")
    parser.add_argument(
        "--tracking",
        choices=["none", "wandb"],
        help="override the config's tracking setting (the run's config copy records it)",
    )
    args = parser.parse_args()

    if args.resume:
        setup_logging()
        resume_yolo(args.resume, args.tracking)
        return
    config = load_config(args.config)
    if args.tracking:
        config["tracking"] = args.tracking
    setup_logging(config.get("log_level", "INFO"))
    train_yolo(config, args.config)


# The guard matters on Windows: data-loader workers start new Python processes
# that re-import this file, and without it each would start training again.
if __name__ == "__main__":
    main()
