"""Build a tile set for a region: reprojected tile images + Robbins labels (circles and YOLO boxes).

Writes to <CRATERS_DATA_DIR>/processed/tiles/<name>/ (layout in src/craters/tiling/write.py).

Example (default: 28 tiles west of Copernicus):
    uv run python scripts/make_tiles.py
    uv run python scripts/make_tiles.py --region -25 -19 6 10 --name dev_copernicus --overwrite
"""

import argparse
import logging
import shutil

import pandas as pd

from craters.config import load_config
from craters.data.robbins import load_robbins
from craters.data.wac import open_wac
from craters.geo.local import NODATA, reproject_tile
from craters.log import setup_logging
from craters.tiling.grid import tile_grid
from craters.tiling.labels import tile_labels, yolo_lines
from craters.tiling.write import tile_set_dir, write_tables, write_tile

logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument(
        "--region",
        nargs=4,
        type=float,
        default=[-25.0, -19.0, 6.0, 10.0],
        metavar=("LON_MIN", "LON_MAX", "LAT_MIN", "LAT_MAX"),
        help="tiles whose centre is inside this box; degrees, east-positive longitude",
    )
    parser.add_argument("--name", default="dev_copernicus", help="tile set folder name")
    parser.add_argument(
        "--overwrite", action="store_true", help="delete an existing tile set of this name first"
    )
    args = parser.parse_args()

    setup_logging()
    config = load_config(args.config)
    tile_size_px, pixel_size_m = config["tile_size_px"], config["pixel_size_m"]

    set_dir = tile_set_dir(args.name)
    if set_dir.exists():
        # Refuse rather than mix in files from an older run (e.g. a bigger region
        # would leave extra tiles behind that aren't in the new tiles.csv).
        if not args.overwrite:
            raise SystemExit(f"{set_dir} already exists; pass --overwrite to replace it")
        logger.info("Deleting old tile set %s", set_dir)
        shutil.rmtree(set_dir)

    grid = tile_grid(*args.region, tile_size_px, pixel_size_m, config["tile_overlap"])
    robbins = load_robbins()

    all_labels = []
    n_dropped_partial = n_tiles_with_nodata = 0
    with open_wac() as src:
        for i, tile in enumerate(grid.itertuples(), start=1):
            image, _, _ = reproject_tile(
                src,
                tile.lon_center_deg,
                tile.lat_center_deg,
                tile_size_px,
                pixel_size_m,
                config["resampling"],
            )
            n_tiles_with_nodata += int((image == NODATA).any())

            labels, n_dropped = tile_labels(
                robbins,
                tile.lon_center_deg,
                tile.lat_center_deg,
                tile_size_px,
                pixel_size_m,
                config["label_min_km"],
                config["label_max_km"],
                config["min_visible_fraction"],
            )
            n_dropped_partial += n_dropped
            write_tile(set_dir, tile.tile_id, image, yolo_lines(labels, tile_size_px))
            all_labels.append(labels.assign(tile_id=tile.tile_id))
            if i % 50 == 0 or i == len(grid):
                logger.info("  %d / %d tiles", i, len(grid))

    craters = pd.concat(all_labels, ignore_index=True)
    # tile_id first so the table reads "which tile, which crater".
    craters = craters[["tile_id", *[c for c in craters.columns if c != "tile_id"]]]
    write_tables(set_dir, grid, craters)

    n_clipped = int((craters["visible_fraction"] < 1).sum())
    logger.info(
        "Summary: %d tiles, %d labels (%d whole, %d clipped at a tile edge), "
        "%d edge craters dropped (< %.0f%% visible), %d tiles with no-data pixels",
        len(grid),
        len(craters),
        len(craters) - n_clipped,
        n_clipped,
        n_dropped_partial,
        100 * config["min_visible_fraction"],
        n_tiles_with_nodata,
    )


if __name__ == "__main__":
    main()
