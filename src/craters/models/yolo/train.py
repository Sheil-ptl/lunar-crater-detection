"""Train an Ultralytics YOLO detector on a tile set, driven by one config file.

What a run does:
1. results/<run_id>/ with a config copy and run_info.json (craters.runs).
2. Training dataset file: train + val only, optionally a seeded random subset
   (craters.tiling.subset). Test tiles are never listed.
3. Pretrained weights from <CRATERS_DATA_DIR>/models/ (downloaded once).
4. Ultralytics trains; its outputs (curves, sample predictions, weights) go to
   results/<run_id>/train/.

An interrupted run carries on from its last epoch with resume_yolo(run_dir).

Weights & Biases is controlled by the config's `tracking` key ("none" or
"wandb"), so the repo trains without an account. results/ stays the source of
truth either way; W&B only gets a copy of the training curves.
"""

import json
import logging
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import yaml

from craters.config import get_data_dir
from craters.runs import git_commit, start_run
from craters.tiling.fast_copy import training_set_dir
from craters.tiling.subset import write_training_dataset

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

    # The SSD copy if there is an up-to-date one (CRATERS_FAST_DIR), else the main set.
    set_dir = training_set_dir(config["tile_set"])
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

    with _wandb_run(use_wandb, config, run_id, run_dir):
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

    logger.info("Run %s finished: %s", run_id, run_dir)
    return run_dir


def resume_yolo(run_dir: Path, tracking: str | None = None) -> Path:
    """Carry on an interrupted run from its last saved epoch, in the same folder.

    Everything (data, model, settings, epoch count, optimizer state) comes from
    the checkpoint, via Ultralytics' own resume, so the finished run is the same
    as if it had never stopped. tracking overrides the run's saved setting
    (e.g. if W&B wasn't logged in the first time); the W&B run, if any,
    continues under the same ID so its curves stay in one piece.
    """
    run_dir = Path(run_dir)
    last = run_dir / "train" / "weights" / "last.pt"
    if not last.exists():
        raise FileNotFoundError(f"No checkpoint to resume from: {last}")
    config = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    use_wandb = check_tracking(tracking or config["tracking"]) == "wandb"
    _note_resume(run_dir)

    _configure_ultralytics(use_wandb, get_data_dir() / "models")
    from ultralytics import YOLO

    with _wandb_run(use_wandb, config, run_dir.name, run_dir, resume=True):
        YOLO(str(last)).train(resume=True)

    logger.info("Run %s finished: %s", run_dir.name, run_dir)
    return run_dir


def _note_resume(run_dir: Path) -> None:
    """Record each resume (time + code version) in run_info.json."""
    info_path = run_dir / "run_info.json"
    info = json.loads(info_path.read_text(encoding="utf-8"))
    commit, dirty = git_commit()
    info.setdefault("resumed", []).append(
        {
            "at": datetime.now().isoformat(timespec="seconds"),
            "git_commit": commit,
            "uncommitted_changes": dirty,
        }
    )
    info_path.write_text(json.dumps(info, indent=2), encoding="utf-8")


def wandb_run_id(run_dir: Path) -> str | None:
    """ID of the W&B run logged from this run folder, or None if there isn't one.

    wandb keeps a run-<id>.wandb file per run under <run_dir>/wandb/; the newest
    is the one to continue.
    """
    files = list((Path(run_dir) / "wandb").glob("run-*/run-*.wandb"))
    if not files:
        return None
    newest = max(files, key=lambda f: f.stat().st_mtime)
    return newest.stem.removeprefix("run-")


@contextmanager
def _wandb_run(use_wandb: bool, config: dict, run_id: str, run_dir: Path, resume: bool = False):
    """Open a W&B run around training if use_wandb, and always close it after.

    Started here, not by Ultralytics, so the run gets our project name and run
    ID; Ultralytics logs into a run that already exists. On resume the same W&B
    run is continued if one exists.
    """
    if not use_wandb:
        yield
        return
    import wandb

    previous_id = wandb_run_id(run_dir) if resume else None
    wandb.init(
        project=config["wandb_project"],
        name=run_id,
        config=config,
        dir=str(run_dir),
        id=previous_id,
        resume="allow" if previous_id else None,
    )
    try:
        yield
    finally:
        wandb.finish()
