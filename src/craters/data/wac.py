"""Open the LROC WAC global mosaic and cut out regions by lat/lon.

The mosaic is one 109,164 x 54,582 px GeoTIFF (100 m/px, equirectangular,
lon -180..180). rasterio reads only the window asked for, so a region never
needs the whole 6 GB in memory.
"""

import logging
from pathlib import Path

import numpy as np
import rasterio
from affine import Affine
from pyproj import CRS
from rasterio.windows import Window, from_bounds

from craters.data.download import dataset_path
from craters.geo.crs import lonlat_to_map, moon_radius_m

logger = logging.getLogger(__name__)


def open_wac(path: Path | None = None) -> rasterio.DatasetReader:
    """Open the WAC mosaic. Use as a context manager: `with open_wac() as src: ...`.

    path defaults to the downloaded file under CRATERS_DATA_DIR
    (run scripts/download_data.py --datasets wac first).
    """
    src = rasterio.open(path or dataset_path("wac"))

    # Every lat/lon conversion assumes the IAU 2015 sphere. If a different
    # mosaic (or a re-released one) used another radius, positions would be off
    # by kilometres with no error, so check up front.
    mosaic_radius_m = CRS.from_wkt(src.crs.to_wkt()).ellipsoid.semi_major_metre
    if not np.isclose(mosaic_radius_m, moon_radius_m()):
        src.close()
        raise ValueError(f"WAC radius {mosaic_radius_m} m != IAU 2015 Moon {moon_radius_m()} m")

    return src


def read_region(
    src: rasterio.DatasetReader,
    lon_min_deg: float,
    lon_max_deg: float,
    lat_min_deg: float,
    lat_max_deg: float,
) -> tuple[np.ndarray, Affine]:
    """Read the pixels covering a lon/lat box.

    Returns (image, transform): image is a 2D uint8 array (0 = no data), and
    transform maps the cut-out's pixel coordinates to map metres, so the
    cut-out stays georeferenced.
    """
    x_min_m, y_min_m = lonlat_to_map(src.crs, lon_min_deg, lat_min_deg)
    x_max_m, y_max_m = lonlat_to_map(src.crs, lon_max_deg, lat_max_deg)

    # Snap to whole pixels so the cut-out lines up exactly with the mosaic grid.
    window = from_bounds(x_min_m, y_min_m, x_max_m, y_max_m, transform=src.transform)
    window = window.round_offsets().round_lengths()
    window = window.intersection(Window(0, 0, src.width, src.height))

    image = src.read(1, window=window)
    transform = src.window_transform(window)
    logger.info(
        "Read WAC region lon %.2f..%.2f, lat %.2f..%.2f: %d x %d px",
        lon_min_deg,
        lon_max_deg,
        lat_min_deg,
        lat_max_deg,
        image.shape[1],
        image.shape[0],
    )
    return image, transform
