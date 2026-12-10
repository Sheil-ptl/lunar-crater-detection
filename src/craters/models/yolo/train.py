"""Train an Ultralytics YOLO detector on a tile set, driven by one config file.

What a run does:
1. results/<run_id>/ with a config copy and run_info.json (craters.runs).
2. Training dataset file: train + val only, optionally a seeded random subset
   (craters.tiling.subset). Test tiles are never listed.
3. Pretrained weights from <CRATERS_DATA_DIR>/models/ (downloaded once).
4. Ultralytics trains; its outputs (curves, sample predictions, weights) go to
   results/<run_id>/train/.

Weights & Biases is controlled by the config's `tracking` key ("none" or
"wandb"), so the repo trains without an account. results/ stays the source of
truth either way; W&B only gets a copy of the training curves.
"""

import json
import logging
from pathlib import Path

from craters.config import get_data_dir
from craters.runs import start_run
from craters.tiling.subset import write_training_dataset
from craters.tiling.write import tile_set_dir

logger = logging.getLogger(__name__)

TRACKING_OPTIONS = ("none", "wandb")


def check_tracking(tracking: str) -> str:
    """Return the tracking setting if valid, else fail before any work starts.

    A typo like "wandB" would otherwise silently mean "no tracking", and the
    missing W&B run would only be noticed after hours of training.
    """
    if tracking not in TRACKING_OPTIONS:
        raise ValueError(f"tracking must be one of {TRACKING_OPTIONS}, got {tracking!r}")
    return tracking


def _configure_ultralytics(use_wandb: bool, weights_dir: Path) -> None:
    """Point Ultralytics at our weights folder and switch its W&B logging on or off.

    These are Ultralytics' own saved settings (a file in the user's profile), so
    they're set explicitly at the start of every run rather than trusted from
    whatever an earlier run left there.
    """
    from ultralytics import settings

    # weights_dir: Ultralytics' AMP self-check loads the nano model by name; with
    # this it finds our copy instead of downloading another into the repo folder.
    settings.update({"wandb": use_wandb, "weights_dir": str(weights_dir)})


def train_yolo(config: dict, config_path: Path) -> Path:
    """Train YOLO as described by config; return the run folder results/<run_id>/.

    Config keys: run_name, seed, tracking, wandb_project, tile_set, subset
    (name + tiles per split, null = all), model (weights file name, e.g.
    yolo26n.pt) and yolo (passed unchanged to Ultralytics' train()).
    """
    tracking = check_tracking(config["tracking"])
    run_id, run_dir = start_run(config, config_path)

    set_dir = tile_set_dir(config["tile_set"])
    # Train at the tile size the set was built with, read from the set itself so
    # the two can't disagree.
    build_settings = json.loads((set_dir / "build_settings.json").read_text(encoding="utf-8"))
    tile_size_px = build_settings["tiles"]["tile_size_px"]
    subset = config["subset"]
    data_yaml = write_training_dataset(
        set_dir,
        subset["name"],
        {split: subset.get(split) for split in ("train", "val")},
        int(config["seed"]),
    )

    weights_dir = get_data_dir() / "models"
    weights_dir.mkdir(parents=True, exist_ok=True)
    use_wandb = tracking == "wandb"
    _configure_ultralytics(use_wandb, weights_dir)

    # Imported here, not at the top: importing ultralytics is slow and prints
    # banners, and nothing else in this module needs it.
    from ultralytics import YOLO

    if use_wandb:
        import wandb

        # Started here so the W&B run gets our project and run ID; Ultralytics
        # logs into a run that already exists instead of making its own.
        wandb.init(project=config["wandb_project"], name=run_id, config=config, dir=str(run_dir))
    try:
        # A known model name (e.g. yolo26n.pt) is downloaded to this path the
        # first time, from Ultralytics' GitHub releases.
        model = YOLO(str(weights_dir / config["model"]))
        model.train(
            data=str(data_yaml),
            imgsz=tile_size_px,
            seed=int(config["seed"]),
            deterministic=True,
            # Absolute project folder: Ultralytics otherwise puts runs under its
            # own runs/ directory. exist_ok=False so it never reuses a folder.
            project=str(run_dir.resolve()),
            name="train",
            exist_ok=False,
            **config["yolo"],
        )
    finally:
        if use_wandb:
            wandb.finish()

    logger.info("Run %s finished: %s", run_id, run_dir)
    return run_dir
