"""Build a tile set in parallel: tile images, YOLO labels, label tables and split lists.

Work is split by grid row (one latitude band of tiles), for two reasons:
- Speed: the WAC GeoTIFF stores whole image rows, so reading any tile pulls
  in full-width mosaic rows. Doing a whole grid row in one worker means those
  mosaic rows are read from disk once and reused for ~400 tiles.
- Resuming: each finished row writes its own small "part" files. If the run
  is interrupted, `resume=True` skips rows whose parts exist and redoes the rest.

Output (layout as in tiling/write.py, plus):
    tiles.parquet      every tile: id, centre, split, n_labels, n_dropped_partial, has_nodata
    craters.parquet    every label (circles; source of truth)
    train.txt / val.txt / test.txt   image lists for Ultralytics
    dataset.yaml       Ultralytics dataset file pointing at those lists
    build_settings.json  the settings used, so a resume can't mix settings
    parts/             per-row tables (kept, so a resume can rebuild the totals)
"""

import json
import logging
import math
import multiprocessing
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd
import rasterio
import yaml

from craters.data.wac import open_wac
from craters.geo.crs import moon_radius_m
from craters.geo.local import NODATA, reproject_tile
from craters.log import setup_logging
from craters.tiling.labels import LABEL_COLUMNS, tile_labels, yolo_lines
from craters.tiling.splits import SPLITS
from craters.tiling.write import write_tile

logger = logging.getLogger(__name__)

# Per-worker GDAL read cache. One grid row needs ~600 mosaic rows x 109 KB =
# ~65 MB, so 256 MB holds it with room to spare, and 8 workers stay ~2 GB.
_GDAL_CACHE_MB = 256


@dataclass(frozen=True)
class TileSettings:
    """Everything that decides what a tile set contains. Saved with the set."""

    tile_size_px: int
    pixel_size_m: float
    resampling: str
    label_min_km: float
    label_max_km: float
    min_visible_fraction: float

    @classmethod
    def from_config(cls, config: dict) -> "TileSettings":
        """Pick the tile settings out of a loaded config dict."""
        return cls(
            tile_size_px=int(config["tile_size_px"]),
            pixel_size_m=float(config["pixel_size_m"]),
            resampling=str(config["resampling"]),
            label_min_km=float(config["label_min_km"]),
            label_max_km=float(config["label_max_km"]),
            min_visible_fraction=float(config["min_visible_fraction"]),
        )


# --- Worker side ----------------------------------------------------------------
# Each worker process opens the mosaic once (in _init_worker) and keeps it open.

_worker_src = None


def _init_worker(mosaic_path: str | None) -> None:
    global _worker_src
    setup_logging("WARNING")  # workers only report problems; progress comes from the parent
    # Enter a GDAL environment for the worker's lifetime, with a bounded cache.
    rasterio.Env(GDAL_CACHEMAX=_GDAL_CACHE_MB).__enter__()
    _worker_src = open_wac(Path(mosaic_path) if mosaic_path else None)


def _row_part_paths(set_dir: Path, row: int) -> tuple[Path, Path]:
    parts = set_dir / "parts"
    return parts / f"row{row:+04d}_tiles.parquet", parts / f"row{row:+04d}_labels.parquet"


def _write_parquet_atomically(table: pd.DataFrame, path: Path) -> None:
    # Write to a temporary name, then rename: a half-written file from an
    # interrupted run never sits at the real name looking finished.
    tmp = path.with_name(path.name + ".tmp")
    table.to_parquet(tmp, index=False)
    tmp.replace(path)


def _build_row(task: tuple) -> tuple[int, int]:
    """Make every tile in one grid row. Returns (row, number of tiles)."""
    row, tiles, craters, set_dir, settings = task
    tile_rows, label_tables = [], []
    for tile in tiles.itertuples():
        image, _, _ = reproject_tile(
            _worker_src,
            tile.lon_center_deg,
            tile.lat_center_deg,
            settings.tile_size_px,
            settings.pixel_size_m,
            settings.resampling,
        )
        labels, n_dropped = tile_labels(
            craters,
            tile.lon_center_deg,
            tile.lat_center_deg,
            settings.tile_size_px,
            settings.pixel_size_m,
            settings.label_min_km,
            settings.label_max_km,
            settings.min_visible_fraction,
        )
        write_tile(set_dir, tile.tile_id, image, yolo_lines(labels, settings.tile_size_px))
        tile_rows.append(
            {
                "tile_id": tile.tile_id,
                "n_labels": len(labels),
                "n_dropped_partial": n_dropped,
                "has_nodata": bool((image == NODATA).any()),
            }
        )
        label_tables.append(labels.assign(tile_id=tile.tile_id))

    labels_all = pd.concat(label_tables, ignore_index=True)
    labels_all = labels_all[["tile_id", *LABEL_COLUMNS]]
    tiles_path, labels_path = _row_part_paths(set_dir, row)
    # Labels first, tiles last: the tiles part is the "row finished" marker.
    _write_parquet_atomically(labels_all, labels_path)
    _write_parquet_atomically(pd.DataFrame(tile_rows), tiles_path)
    return row, len(tiles)


# --- Parent side ----------------------------------------------------------------


def _check_settings(set_dir: Path, settings: TileSettings, bands: dict, resume: bool) -> None:
    """Save the build settings, or on resume check they match the saved ones."""
    path = set_dir / "build_settings.json"
    current = {"tiles": asdict(settings), "bands": bands}
    if resume and path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved != current:
            raise ValueError(
                f"Can't resume {set_dir}: it was built with different settings "
                f"({path}). Use --overwrite to start again."
            )
        return
    set_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(current, indent=2), encoding="utf-8")


def _craters_near_row(craters: pd.DataFrame, lat_deg: float, settings: TileSettings):
    """Craters that could touch any tile in a row, so each task carries only those."""
    half_diagonal_m = math.sqrt(2) * settings.tile_size_px * settings.pixel_size_m / 2
    reach_m = half_diagonal_m + settings.label_max_km * 1000 / 2
    reach_deg = math.degrees(reach_m / moon_radius_m()) + 0.1  # a little extra; exact test later
    near = (craters["lat_deg"] - lat_deg).abs() <= reach_deg
    return craters.loc[near, ["lat_deg", "lon_deg", "diameter_km", "crater_id"]]


def write_dataset_yaml(set_dir: Path) -> Path:
    """Write the Ultralytics dataset file for a tile set on this machine.

    The data folder differs between machines, so `path` is the absolute folder
    here; re-run this (train.py will) after copying a set to another machine.
    The split lists use "./images/..." lines, which Ultralytics reads relative
    to the list file, so they stay valid anywhere.
    """
    path = set_dir / "dataset.yaml"
    dataset = {
        "path": set_dir.resolve().as_posix(),
        **{split: f"{split}.txt" for split in SPLITS},
        "names": {0: "crater"},
    }
    path.write_text(yaml.safe_dump(dataset, sort_keys=False), encoding="utf-8")
    return path


def build_tile_set(
    grid: pd.DataFrame,
    craters: pd.DataFrame,
    set_dir: Path,
    settings: TileSettings,
    bands: dict,
    n_workers: int = 1,
    resume: bool = False,
    mosaic_path: Path | None = None,
) -> dict:
    """Build every tile in `grid` (which must have a `split` column) into set_dir.

    craters: crater-schema table with crater_id (e.g. load_robbins()).
    bands: the split bands used, saved with the set so a resume can't mix them.
    n_workers: processes to use; 1 runs in this process (easier to debug).
    mosaic_path: defaults to the downloaded WAC (tests pass a synthetic one).
    Returns a summary dict (tiles and labels per split, problems counted).
    """
    if not grid["split"].isin(SPLITS).all():
        raise ValueError("grid must only contain kept tiles (split in train/val/test)")
    set_dir = Path(set_dir)
    _check_settings(set_dir, settings, bands, resume)
    (set_dir / "parts").mkdir(parents=True, exist_ok=True)

    tasks = []
    for row, tiles in grid.groupby("row", sort=False):
        tiles_part, _ = _row_part_paths(set_dir, row)
        if resume and tiles_part.exists():
            continue
        lat_deg = float(tiles["lat_center_deg"].iloc[0])
        craters_near = _craters_near_row(craters, lat_deg, settings)
        tasks.append((row, tiles, craters_near, set_dir, settings))
    n_todo = sum(len(task[1]) for task in tasks)
    logger.info(
        "Building %d of %d tiles (%d rows) with %d worker(s)",
        n_todo,
        len(grid),
        len(tasks),
        n_workers,
    )

    start, n_done = time.time(), 0

    def report(row: int, n_tiles: int) -> None:
        nonlocal n_done
        n_done += n_tiles
        elapsed_s = time.time() - start
        eta_min = elapsed_s / n_done * (n_todo - n_done) / 60
        logger.info(
            "  row %+04d done (%d tiles): %d / %d, %.1f min so far, ~%.0f min left",
            row,
            n_tiles,
            n_done,
            n_todo,
            elapsed_s / 60,
            eta_min,
        )

    mosaic_arg = str(mosaic_path) if mosaic_path else None
    if n_workers == 1:
        # In this process: open the mosaic in `with` blocks so it's closed again
        # afterwards (worker processes instead keep theirs open until they exit).
        global _worker_src
        with rasterio.Env(GDAL_CACHEMAX=_GDAL_CACHE_MB), open_wac(mosaic_path) as src:
            _worker_src = src
            try:
                for task in tasks:
                    report(*_build_row(task))
            finally:
                _worker_src = None
    elif tasks:
        # "spawn" is the only start method on Windows; set it everywhere so
        # behaviour is the same on Linux (Kaggle) too.
        context = multiprocessing.get_context("spawn")
        with context.Pool(n_workers, initializer=_init_worker, initargs=(mosaic_arg,)) as pool:
            for row, n_tiles in pool.imap_unordered(_build_row, tasks):
                report(row, n_tiles)

    return _combine_parts(grid, set_dir)


def _combine_parts(grid: pd.DataFrame, set_dir: Path) -> dict:
    """Merge the per-row parts into the final tables, split lists and dataset.yaml."""
    parts = set_dir / "parts"
    tile_stats = pd.concat(
        [pd.read_parquet(p) for p in sorted(parts.glob("row*_tiles.parquet"))], ignore_index=True
    )
    labels = pd.concat(
        [pd.read_parquet(p) for p in sorted(parts.glob("row*_labels.parquet"))], ignore_index=True
    )
    tiles = grid.merge(tile_stats, on="tile_id", how="left", validate="one_to_one")
    missing = tiles["n_labels"].isna()
    if missing.any():
        raise RuntimeError(f"{int(missing.sum())} tiles have no results; re-run with --resume")
    tiles["n_labels"] = tiles["n_labels"].astype(int)
    tiles["n_dropped_partial"] = tiles["n_dropped_partial"].astype(int)

    tiles.to_parquet(set_dir / "tiles.parquet", index=False)
    labels.to_parquet(set_dir / "craters.parquet", index=False)
    for split in SPLITS:
        ids = tiles.loc[tiles["split"] == split, "tile_id"].sort_values()
        lines = [f"./images/{tile_id}.png" for tile_id in ids]
        (set_dir / f"{split}.txt").write_text(
            "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8"
        )
    write_dataset_yaml(set_dir)

    split_of = tiles.set_index("tile_id")["split"]
    summary = {
        "tiles": tiles["split"].value_counts().reindex(SPLITS, fill_value=0).to_dict(),
        "labels": labels["tile_id"]
        .map(split_of)
        .value_counts()
        .reindex(SPLITS, fill_value=0)
        .to_dict(),
        "labels_clipped": int((labels["visible_fraction"] < 1).sum()),
        "edge_craters_dropped": int(tiles["n_dropped_partial"].sum()),
        "tiles_without_craters": int((tiles["n_labels"] == 0).sum()),
        "tiles_with_nodata": int(tiles["has_nodata"].sum()),
    }
    logger.info("Tile set %s: %s", set_dir, summary)
    return summary
