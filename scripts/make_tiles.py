"""Build a tile set: reprojected tile images + Robbins labels + train/val/test lists.

Tiles come from the global grid, are assigned to splits by configs/splits.yaml
(tiles straddling a band edge or the latitude limit are left out), and are
written to <CRATERS_DATA_DIR>/processed/tiles/<name>/ (see src/craters/tiling/build.py).

Examples:
    # The full Phase 1 set (all ±60°, ~48k tiles, ~6.5 GB):
    uv run python scripts/make_tiles.py --name phase1 --workers 8
    # Carry on after an interruption:
    uv run python scripts/make_tiles.py --name phase1 --workers 8 --resume
    # A small set for quick checks (28 tiles west of Copernicus, all train):
    uv run python scripts/make_tiles.py --name dev_copernicus --region -25 -19 6 10
"""

import argparse
import logging
import shutil

from craters.config import load_config
from craters.data.robbins import load_robbins
from craters.log import setup_logging
from craters.tiling.build import TileSettings, build_tile_set
from craters.tiling.grid import tile_grid
from craters.tiling.splits import assign_splits, split_bands
from craters.tiling.write import tile_set_dir

logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--splits", default="configs/splits.yaml")
    parser.add_argument("--name", required=True, help="tile set folder name, e.g. phase1")
    parser.add_argument(
        "--region",
        nargs=4,
        type=float,
        metavar=("LON_MIN", "LON_MAX", "LAT_MIN", "LAT_MAX"),
        help="only tiles centred in this box (default: the whole Moon within the limit)",
    )
    parser.add_argument("--workers", type=int, default=1, help="parallel processes")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--overwrite", action="store_true", help="delete an existing set first")
    group.add_argument("--resume", action="store_true", help="finish an interrupted build")
    args = parser.parse_args()

    setup_logging()
    config = load_config(args.config)
    splits_config = load_config(args.splits)
    settings = TileSettings.from_config(config)

    set_dir = tile_set_dir(args.name)
    if set_dir.exists() and not args.resume:
        # Refuse rather than mix in files from an older run (e.g. a bigger region
        # would leave extra tiles behind that aren't in the new tile list).
        if not args.overwrite:
            raise SystemExit(f"{set_dir} already exists; pass --resume or --overwrite")
        logger.info("Deleting old tile set %s", set_dir)
        shutil.rmtree(set_dir)

    lat_limit_deg = splits_config["lat_limit_deg"]
    # Rows a little past the limit are included; assign_splits drops any tile
    # that reaches past it.
    region = args.region or [-180.0, 180.0, -lat_limit_deg - 1.0, lat_limit_deg + 1.0]
    grid = tile_grid(*region, settings.tile_size_px, settings.pixel_size_m, config["tile_overlap"])
    held_out = splits_config["held_out"]
    grid = assign_splits(
        grid, split_bands(held_out), settings.tile_size_px, settings.pixel_size_m, lat_limit_deg
    )
    kept = grid[grid["split"] != ""].drop(columns="drop_reason")
    logger.info(
        "%d tiles kept, %d left out (%s)",
        len(kept),
        len(grid) - len(kept),
        grid.loc[grid["split"] == "", "drop_reason"].value_counts().to_dict(),
    )

    summary = build_tile_set(
        kept,
        load_robbins(),
        set_dir,
        settings,
        bands={"lat_limit_deg": lat_limit_deg, "held_out": held_out},
        n_workers=args.workers,
        resume=args.resume,
    )
    logger.info("Done: %s", summary)


if __name__ == "__main__":
    main()
