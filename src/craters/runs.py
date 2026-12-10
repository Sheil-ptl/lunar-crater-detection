"""Things every training run does, whatever the model: run ID, seeds, results folder.

Each run gets its own folder results/<run_id>/ holding a copy of its config and
a run_info.json (git commit, library versions, GPU), so any result can be
traced back to exactly what produced it.
"""

import json
import logging
import platform
import random
import subprocess
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml

logger = logging.getLogger(__name__)

RESULTS_DIR = Path("results")


def git_commit() -> tuple[str, bool]:
    """Short hash of the current git commit, and whether there are uncommitted changes.

    Returns ("nogit", False) outside a git repository, so a run never fails just
    because it was started from a copied folder.
    """
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return "nogit", False
    return commit, bool(status.strip())


def make_run_id(run_name: str, commit: str, dirty: bool, now: datetime | None = None) -> str:
    """Run ID = date + time + short name + git commit, e.g. 20261210-0815-phase1_yolo-42e2698.

    The time is included so two runs on the same day don't collide. "-dirty" is
    added when the code had uncommitted changes: the commit hash alone then
    doesn't describe the code that ran, and the ID says so.
    """
    now = now or datetime.now()
    run_id = f"{now:%Y%m%d-%H%M}-{run_name}-{commit}"
    return run_id + "-dirty" if dirty else run_id


def set_seeds(seed: int) -> None:
    """Seed Python, NumPy and PyTorch (CPU and every GPU) so a run repeats."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def start_run(config: dict, config_path: Path, results_dir: Path = RESULTS_DIR) -> tuple[str, Path]:
    """Create results/<run_id>/ with a config copy and run_info.json; return (run_id, folder).

    config must have run_name and seed. Seeds are set here so no run forgets.
    """
    commit, dirty = git_commit()
    if dirty:
        logger.warning("Uncommitted code changes: run ID marked -dirty")
    run_id = make_run_id(config["run_name"], commit, dirty)
    run_dir = results_dir / run_id
    # exist_ok=False: never write a second run's files into an older run's folder.
    run_dir.mkdir(parents=True, exist_ok=False)

    set_seeds(int(config["seed"]))
    (run_dir / "config.yaml").write_text(
        f"# Copied from {Path(config_path).as_posix()}\n" + yaml.safe_dump(config, sort_keys=False),
        encoding="utf-8",
    )
    run_info = {
        "run_id": run_id,
        "git_commit": commit,
        "uncommitted_changes": dirty,
        "started": datetime.now().isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }
    (run_dir / "run_info.json").write_text(json.dumps(run_info, indent=2), encoding="utf-8")
    logger.info("Run %s -> %s", run_id, run_dir)
    return run_id, run_dir
