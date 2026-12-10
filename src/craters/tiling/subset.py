"""Training dataset files for a tile set: train + val only, optionally a random subset.

A tile set's own dataset.yaml lists train, val and test. Training never gets
that file: it gets dataset_<name>.yaml, which lists only train and val, so no
training run can read a test tile even by mistake (CLAUDE.md: test regions are
used only for final numbers).

A subset (e.g. 300 train + 100 val tiles for a debug run) reuses the tiles
already built, so it costs a few small text files, not a rebuild.
"""

import logging
from pathlib import Path

import numpy as np
import yaml

logger = logging.getLogger(__name__)

TRAINING_SPLITS = ("train", "val")


def write_training_dataset(
    set_dir: Path, name: str, n_tiles: dict[str, int | None], seed: int
) -> Path:
    """Write <split>_<name>.txt for train and val plus dataset_<name>.yaml; return the yaml path.

    n_tiles: tiles to keep per split, e.g. {"train": 300, "val": 100}; None (or
    a split left out) keeps the whole split. Tiles are picked at random with
    `seed`, so the same config always gives the same subset, and random picks
    spread over every band of a split in proportion to its size.
    """
    set_dir = Path(set_dir)
    rng = np.random.default_rng(seed)
    dataset = {"path": set_dir.resolve().as_posix()}
    for split in TRAINING_SPLITS:
        lines = (set_dir / f"{split}.txt").read_text(encoding="utf-8").splitlines()
        n_keep = n_tiles.get(split)
        if n_keep is not None:
            if n_keep > len(lines):
                raise ValueError(f"Asked for {n_keep} {split} tiles, {set_dir} has {len(lines)}")
            # Sorted so the list reads in tile order; the choice itself is random.
            keep = np.sort(rng.choice(len(lines), size=n_keep, replace=False))
            lines = [lines[i] for i in keep]
        # Same folder and "./images/..." lines as the full lists, so Ultralytics
        # resolves them the same way.
        list_name = f"{split}_{name}.txt"
        (set_dir / list_name).write_text("\n".join(lines) + "\n", encoding="utf-8")
        dataset[split] = list_name
        logger.info("%s: %d %s tiles", list_name, len(lines), split)
    dataset["names"] = {0: "crater"}

    path = set_dir / f"dataset_{name}.yaml"
    path.write_text(yaml.safe_dump(dataset, sort_keys=False), encoding="utf-8")
    return path
