"""Write a tile set to disk: tile images, YOLO label files and the two index tables.

Layout under <CRATERS_DATA_DIR>/processed/tiles/<set_name>/:

    tiles.csv        one row per tile: tile_id, row, col, lon/lat centre
    craters.csv      one row per label (the circles; source of truth)
    images/<tile_id>.png    8-bit grayscale, lossless
    labels/<tile_id>.txt    YOLO boxes; empty file = tile with no craters

PNG rather than GeoTIFF: a tile's georeferencing is recomputed exactly from its
centre (geo/local.py), so storing it in every file adds nothing. PNG rather
than JPEG: JPEG's compression artifacts land right on sharp crater rims.
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from craters.config import get_data_dir
from craters.tiling.labels import parse_yolo_lines

logger = logging.getLogger(__name__)


def tile_set_dir(set_name: str) -> Path:
    """Folder for a named tile set, e.g. 'dev_copernicus', under the data folder."""
    return get_data_dir() / "processed" / "tiles" / set_name


def write_tile(set_dir: Path, tile_id: str, image: np.ndarray, label_lines: list[str]) -> None:
    """Save one tile's image as PNG and its YOLO labels as a .txt with the same name."""
    (set_dir / "images").mkdir(parents=True, exist_ok=True)
    (set_dir / "labels").mkdir(parents=True, exist_ok=True)
    Image.fromarray(image).save(set_dir / "images" / f"{tile_id}.png")
    # YOLO treats an empty label file as "no objects here", which is what a
    # crater-free tile should teach, so the file is written even when empty.
    text = "\n".join(label_lines) + ("\n" if label_lines else "")
    (set_dir / "labels" / f"{tile_id}.txt").write_text(text, encoding="utf-8")


def write_tables(set_dir: Path, tiles: pd.DataFrame, craters: pd.DataFrame) -> None:
    """Save the tile index (tiles.csv) and the circle labels (craters.csv)."""
    set_dir.mkdir(parents=True, exist_ok=True)
    # 6 decimals: ~3 cm in lat/lon, 1e-6 px in position. Far below anything
    # meaningful, and it hides float noise like -25.45900000000006.
    tiles.to_csv(set_dir / "tiles.csv", index=False, float_format="%.6f")
    craters.to_csv(set_dir / "craters.csv", index=False, float_format="%.6f")
    logger.info("Wrote %d tiles and %d labels to %s", len(tiles), len(craters), set_dir)


def read_tile_image(set_dir: Path, tile_id: str) -> np.ndarray:
    """Load a tile image back as a 2D uint8 array."""
    return np.asarray(Image.open(set_dir / "images" / f"{tile_id}.png"))


def read_yolo_labels(set_dir: Path, tile_id: str) -> np.ndarray:
    """Load a tile's YOLO labels as an (n, 5) array: class, x_centre, y_centre, width, height."""
    text = (set_dir / "labels" / f"{tile_id}.txt").read_text(encoding="utf-8")
    return parse_yolo_lines(text.splitlines())
