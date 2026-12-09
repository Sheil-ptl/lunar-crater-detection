"""Where tiles go: one fixed global grid of tile centres, at 50% overlap.

Every tile is reprojected to its own local map (geo/local.py), so a tile is
fully described by its centre point. Neighbouring centres are one "stride"
apart on the ground: half a tile (256 px x 100 m = 25.6 km) at 50% overlap.

Layout:
- Rows sit at constant latitude, one stride apart north-south, with row 0 on
  the equator.
- Each row is split evenly all the way round the Moon, into just enough tiles
  that neighbours are at most one stride apart. Rows near the poles are
  shorter, so they get fewer tiles, and the last tile meets the first one at
  ±180° with no leftover sliver.

The grid is global and fixed: a given spot always gets the same tile and the
same tile_id, whichever region is asked for. A region's tiles are the ones
whose centre falls inside it, so each tile belongs to exactly one region.
"""

import logging
import math

import numpy as np
import pandas as pd

from craters.geo.crs import moon_radius_m, pixel_to_lonlat
from craters.geo.local import local_crs, tile_transform

logger = logging.getLogger(__name__)


def tile_stride_m(tile_size_px: int, pixel_size_m: float, overlap: float) -> float:
    """Ground distance (m) between neighbouring tile centres.

    E.g. 512 px tiles at 100 m/px with 0.5 overlap -> 25,600 m.
    """
    if not 0.0 <= overlap < 1.0:
        raise ValueError(f"overlap must be in [0, 1), got {overlap}")
    return tile_size_px * (1.0 - overlap) * pixel_size_m


def _row_layout(row: int, stride_m: float) -> tuple[float, int]:
    """Latitude (deg) of a row and how many tiles go round the Moon on it."""
    radius_m = moon_radius_m()
    # Along a meridian, ground distance = radius x angle, so one stride north
    # is stride / R radians of latitude.
    lat_deg = math.degrees(row * stride_m / radius_m)
    # The row's circle has circumference 2·pi·R·cos(lat). Round the tile count
    # up so the actual spacing is never more than one stride.
    circumference_m = 2 * math.pi * radius_m * math.cos(math.radians(lat_deg))
    return lat_deg, math.ceil(circumference_m / stride_m)


def tile_grid(
    lon_min_deg: float,
    lon_max_deg: float,
    lat_min_deg: float,
    lat_max_deg: float,
    tile_size_px: int,
    pixel_size_m: float,
    overlap: float,
) -> pd.DataFrame:
    """Tiles of the global grid whose centre lies inside a lon/lat box (bounds included).

    Longitudes are east-positive in -180..180 with lon_min < lon_max (boxes
    crossing ±180° aren't supported yet).

    Returns one row per tile: tile_id, row, col, lon_center_deg, lat_center_deg,
    sorted north to south, then west to east.
    """
    if not -180.0 <= lon_min_deg < lon_max_deg <= 180.0:
        raise ValueError(f"need -180 <= lon_min < lon_max <= 180, got {lon_min_deg}, {lon_max_deg}")
    if not -90.0 < lat_min_deg < lat_max_deg < 90.0:
        raise ValueError(f"need -90 < lat_min < lat_max < 90, got {lat_min_deg}, {lat_max_deg}")

    stride_m = tile_stride_m(tile_size_px, pixel_size_m, overlap)
    stride_lat_deg = math.degrees(stride_m / moon_radius_m())

    tiles = []
    for row in range(
        math.ceil(lat_min_deg / stride_lat_deg), math.floor(lat_max_deg / stride_lat_deg) + 1
    ):
        lat_deg, n_cols = _row_layout(row, stride_m)
        lon_step_deg = 360.0 / n_cols
        # Column j's centre is at -180 + (j + 0.5) * step: the first and last
        # tiles sit half a step either side of ±180°, so the row wraps evenly.
        # Solve that for j to get the columns inside [lon_min, lon_max].
        col_first = math.ceil((lon_min_deg + 180.0) / lon_step_deg - 0.5)
        col_last = math.floor((lon_max_deg + 180.0) / lon_step_deg - 0.5)
        for col in range(max(col_first, 0), min(col_last, n_cols - 1) + 1):
            tiles.append(
                {
                    # Signed, zero-padded row so IDs sort and read naturally:
                    # r+012_c045 is 12 rows north of the equator.
                    "tile_id": f"r{row:+04d}_c{col:03d}",
                    "row": row,
                    "col": col,
                    "lon_center_deg": -180.0 + (col + 0.5) * lon_step_deg,
                    "lat_center_deg": lat_deg,
                }
            )

    grid = pd.DataFrame(
        tiles, columns=["tile_id", "row", "col", "lon_center_deg", "lat_center_deg"]
    )
    grid = grid.sort_values(["row", "col"], ascending=[False, True], ignore_index=True)
    logger.info(
        "%d tiles (stride %.1f km) with centres in lon %.2f..%.2f, lat %.2f..%.2f",
        len(grid),
        stride_m / 1000,
        lon_min_deg,
        lon_max_deg,
        lat_min_deg,
        lat_max_deg,
    )
    return grid


def tile_footprint_lonlat(
    lon_center_deg: float,
    lat_center_deg: float,
    tile_size_px: int,
    pixel_size_m: float,
    n_per_edge: int = 20,
) -> tuple[np.ndarray, np.ndarray]:
    """Outline of a tile on the Moon as closed lon/lat arrays (degrees), for maps and checks.

    Walks the tile's border in pixel coordinates and converts through the
    tile's own projection, so the outline is exactly the ground the tile covers.
    """
    edge_px = np.linspace(0.0, tile_size_px, n_per_edge, endpoint=False)
    full_px = np.full(n_per_edge, float(tile_size_px))
    zeros = np.zeros(n_per_edge)
    # Clockwise from the top-left corner: top, right, bottom, left edges.
    x_px = np.concatenate([edge_px, full_px, tile_size_px - edge_px, zeros, [0.0]])
    y_px = np.concatenate([zeros, edge_px, full_px, tile_size_px - edge_px, [0.0]])
    crs = local_crs(lon_center_deg, lat_center_deg)
    lon_deg, lat_deg = pixel_to_lonlat(crs, tile_transform(tile_size_px, pixel_size_m), x_px, y_px)
    return np.asarray(lon_deg), np.asarray(lat_deg)
