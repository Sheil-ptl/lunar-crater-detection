"""A copy of a tile set's train + val tiles on a fast drive (SSD), for training.

Why: training reads every tile once per epoch in random order. On the desktop
the tiles live on a hard drive, where each random read costs a seek: measured
25 tiles/s, so ~27 min of pure reading per epoch over 41k tiles. The same reads
from an SSD (or RAM) run at well over 1,000 tiles/s.

The copy is optional and machine-specific, like the data folder itself: its
location comes from the CRATERS_FAST_DIR environment variable. Only training
reads it; make_tiles.py always writes to the main data folder, so the copy can
be deleted at any time and rebuilt with scripts/copy_tiles_fast.py. Test tiles
are never copied: training doesn't need them.
"""

import json
import logging
import os
import shutil
from pathlib import Path

from craters.tiling.subset import TRAINING_SPLITS
from craters.tiling.write import tile_set_dir

logger = logging.getLogger(__name__)

FAST_DIR_ENV_VAR = "CRATERS_FAST_DIR"

# Files that describe the set; copied so the fast copy can be checked against
# the main one and so training finds the split lists next to the images.
_SET_FILES = ("build_settings.json", *(f"{split}.txt" for split in TRAINING_SPLITS))
# Records which build of the main set was copied. A rebuild with identical
# settings (e.g. the 1.4b seam fix) changes pixels but not the files above;
# build_settings.json is rewritten on every build, so its timestamp tells.
_STAMP = "copied_from.json"


def _build_stamp(main_dir: Path) -> dict:
    return {"build_settings_mtime_ns": (main_dir / "build_settings.json").stat().st_mtime_ns}


def fast_set_dir(set_name: str) -> Path | None:
    """Folder of the fast copy of a tile set, or None if CRATERS_FAST_DIR isn't set."""
    value = os.environ.get(FAST_DIR_ENV_VAR)
    if not value:
        return None
    return Path(value) / "tiles" / set_name


def _listed_tiles(set_dir: Path) -> list[str]:
    """Tile IDs in the train and val lists ("./images/<id>.png" lines)."""
    tile_ids = []
    for split in TRAINING_SPLITS:
        for line in (set_dir / f"{split}.txt").read_text(encoding="utf-8").splitlines():
            tile_ids.append(Path(line).stem)
    return tile_ids


def _copy_size_bytes(set_dir: Path, tile_ids: list[str]) -> int:
    return sum(
        (set_dir / folder / f"{tile_id}{ext}").stat().st_size
        for tile_id in tile_ids
        for folder, ext in (("images", ".png"), ("labels", ".txt"))
    )


def copy_for_training(set_name: str, fast_dir: Path, min_free_gb: float) -> Path:
    """Copy a set's train + val images and labels to fast_dir/tiles/<set_name>/; return it.

    Refuses (before copying anything) if the drive would be left with less than
    min_free_gb free, since the fast drive is usually the small system drive.
    Tiles already copied are skipped, so an interrupted copy can be re-run and
    carries on; a copy of an older build of the set is deleted and redone.
    """
    src_dir = tile_set_dir(set_name)
    dst_dir = Path(fast_dir) / "tiles" / set_name
    tile_ids = _listed_tiles(src_dir)

    stamp_file = dst_dir / _STAMP
    if stamp_file.exists():
        if json.loads(stamp_file.read_text(encoding="utf-8")) != _build_stamp(src_dir):
            # A copy of an older build must not be "carried on": its files exist
            # but hold old pixels, so they'd all be skipped. Start from empty.
            logger.info("Main set was rebuilt since the last copy: deleting %s", dst_dir)
            shutil.rmtree(dst_dir)
        else:
            # Same build: only new or missing tiles get copied. The stamp is
            # removed meanwhile so training won't use a copy that's mid-update.
            stamp_file.unlink()

    to_copy = [
        tile_id
        for tile_id in tile_ids
        if not all(
            (dst_dir / folder / f"{tile_id}{ext}").exists()
            for folder, ext in (("images", ".png"), ("labels", ".txt"))
        )
    ]
    needed_gb = _copy_size_bytes(src_dir, to_copy) / 1e9
    dst_dir.mkdir(parents=True, exist_ok=True)
    free_gb = shutil.disk_usage(dst_dir).free / 1e9
    logger.info(
        "%d of %d train+val tiles to copy (%.1f GB); %.1f GB free on the fast drive",
        len(to_copy),
        len(tile_ids),
        needed_gb,
        free_gb,
    )
    if free_gb - needed_gb < min_free_gb:
        raise RuntimeError(
            f"Copying would leave {free_gb - needed_gb:.1f} GB free on {dst_dir.anchor}, "
            f"below the {min_free_gb:g} GB minimum. Free up space or lower --min-free-gb."
        )

    (dst_dir / "images").mkdir(exist_ok=True)
    (dst_dir / "labels").mkdir(exist_ok=True)
    # Sorted: neighbouring tile IDs were written around the same time, so this
    # order reads the hard drive with fewer long seeks than list order.
    for i, tile_id in enumerate(sorted(to_copy), start=1):
        for folder, ext in (("images", ".png"), ("labels", ".txt")):
            src = src_dir / folder / f"{tile_id}{ext}"
            dst = dst_dir / folder / f"{tile_id}{ext}"
            # Copy to a temporary name, then rename: a copy cut off half-way
            # never leaves a truncated file that looks complete.
            tmp = dst.with_name(dst.name + ".part")
            shutil.copyfile(src, tmp)
            tmp.replace(dst)
        if i % 2000 == 0 or i == len(to_copy):
            logger.info("  copied %d / %d tiles", i, len(to_copy))

    # Set files and stamp last: their presence marks the copy as complete.
    for name in _SET_FILES:
        shutil.copyfile(src_dir / name, dst_dir / name)
    stamp_file.write_text(json.dumps(_build_stamp(src_dir)), encoding="utf-8")
    return dst_dir


def training_set_dir(set_name: str) -> Path:
    """Where training should read a tile set from: the fast copy if usable, else the main set.

    The fast copy is used only if it's complete and matches the main set (same
    build, build settings and split lists); otherwise the main set is used, with a
    warning saying why, so a stale copy can never be trained on silently.
    """
    main_dir = tile_set_dir(set_name)
    fast_dir = fast_set_dir(set_name)
    if fast_dir is None:
        return main_dir
    stamp_file = fast_dir / _STAMP
    problem = None
    if not stamp_file.exists():
        problem = "copy not finished"
    elif json.loads(stamp_file.read_text(encoding="utf-8")) != _build_stamp(main_dir):
        problem = "main set was rebuilt since the copy"
    else:
        for name in _SET_FILES:
            if (fast_dir / name).read_bytes() != (main_dir / name).read_bytes():
                problem = f"{name} differs"
    if problem:
        logger.warning(
            "Not using fast copy %s (%s); reading tiles from %s. "
            "Re-run scripts/copy_tiles_fast.py to refresh it.",
            fast_dir,
            problem,
            main_dir,
        )
        return main_dir
    logger.info("Reading tiles from the fast copy %s", fast_dir)
    return fast_dir
