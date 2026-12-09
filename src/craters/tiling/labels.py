"""Training labels for one tile: Robbins craters as circles in tile pixels, and as YOLO boxes.

The circle table (x_px, y_px, radius_px, ...) is the source of truth; YOLO
boxes are made from it. U-Net rim rings (Phase 2) and evaluation need circles,
not boxes, so nothing is lost by keeping circles first.

Rules (values in the config):
- Only craters label_min_km..label_max_km across (Phase 1: 1-20 km).
- A crater cut by the tile edge is kept, with its box clipped to the tile, if
  at least min_visible_fraction of its box is inside. Leaving a visible
  half-crater unlabelled would teach the model "this rim is not a crater".
  Thanks to the 50% overlap, the same crater is whole in a neighbouring tile.
"""

import logging
import math

import numpy as np
import pandas as pd

from craters.geo.crs import lonlat_to_pixel, moon_radius_m
from craters.geo.local import local_crs, tile_transform

logger = logging.getLogger(__name__)

# One class only: YOLO class index 0 = "crater".
CRATER_CLASS = 0

LABEL_COLUMNS = [
    "crater_id",
    "x_px",
    "y_px",
    "radius_px",
    "diameter_km",
    "lat_deg",
    "lon_deg",
    "visible_fraction",
]


def _nearby(
    craters: pd.DataFrame, lon_center_deg: float, lat_center_deg: float, reach_m: float
) -> pd.DataFrame:
    """Cheap first cut: craters within a lon/lat box reach_m around the tile centre.

    Only narrows 1.3 M craters down to a few hundred; the exact test is done in
    tile pixels afterwards. Longitude differences are wrapped to -180..180 so a
    tile on the ±180° line still finds craters on both sides.
    """
    reach_lat_deg = math.degrees(reach_m / moon_radius_m())
    # East-west, a degree of longitude shrinks with cos(lat); use the most
    # poleward latitude the box reaches so the box is never too narrow.
    lat_far_deg = min(abs(lat_center_deg) + reach_lat_deg, 89.0)
    reach_lon_deg = reach_lat_deg / math.cos(math.radians(lat_far_deg))

    dlon_deg = (craters["lon_deg"] - lon_center_deg + 180.0) % 360.0 - 180.0
    near = (dlon_deg.abs() <= reach_lon_deg) & (
        (craters["lat_deg"] - lat_center_deg).abs() <= reach_lat_deg
    )
    return craters[near]


def tile_labels(
    craters: pd.DataFrame,
    lon_center_deg: float,
    lat_center_deg: float,
    tile_size_px: int,
    pixel_size_m: float,
    label_min_km: float,
    label_max_km: float,
    min_visible_fraction: float,
) -> tuple[pd.DataFrame, int]:
    """Craters to label in one tile, as circles in the tile's pixel coordinates.

    craters is a crater-schema table with crater_id (e.g. from load_robbins()).
    Returns (labels, n_dropped_partial): labels has LABEL_COLUMNS, one row per
    kept crater; n_dropped_partial counts craters in range that were dropped
    because less than min_visible_fraction of their box was inside the tile.
    """
    in_size = craters["diameter_km"].between(label_min_km, label_max_km)
    # Reach: tile centre to corner (half-diagonal) plus the largest radius, so
    # a big crater centred just outside a corner but overlapping it is found.
    half_diagonal_m = math.sqrt(2) * tile_size_px * pixel_size_m / 2
    reach_m = half_diagonal_m + label_max_km * 1000 / 2
    candidates = _nearby(craters[in_size], lon_center_deg, lat_center_deg, reach_m)

    crs = local_crs(lon_center_deg, lat_center_deg)
    x_px, y_px = lonlat_to_pixel(
        crs,
        tile_transform(tile_size_px, pixel_size_m),
        candidates["lon_deg"].to_numpy(),
        candidates["lat_deg"].to_numpy(),
    )
    # Stereographic keeps craters round, and its scale error inside a tile is
    # ~0.01%, so the radius in pixels is just ground radius / pixel size.
    radius_px = candidates["diameter_km"].to_numpy() * 1000 / 2 / pixel_size_m

    labels = pd.DataFrame(
        {
            "crater_id": candidates["crater_id"].to_numpy(),
            "x_px": x_px,
            "y_px": y_px,
            "radius_px": radius_px,
            "diameter_km": candidates["diameter_km"].to_numpy(),
            "lat_deg": candidates["lat_deg"].to_numpy(),
            "lon_deg": candidates["lon_deg"].to_numpy(),
        }
    )
    labels["visible_fraction"] = _visible_fraction(labels, tile_size_px)

    overlaps_tile = labels["visible_fraction"] > 0
    keep = labels["visible_fraction"] >= min_visible_fraction
    n_dropped_partial = int((overlaps_tile & ~keep).sum())
    return labels[keep].reset_index(drop=True)[LABEL_COLUMNS], n_dropped_partial


def _clipped_box_px(labels: pd.DataFrame, tile_size_px: int):
    """Each crater's square box (x_min, y_min, x_max, y_max), clipped to the tile, in px."""
    x_min = np.clip(labels["x_px"] - labels["radius_px"], 0, tile_size_px)
    x_max = np.clip(labels["x_px"] + labels["radius_px"], 0, tile_size_px)
    y_min = np.clip(labels["y_px"] - labels["radius_px"], 0, tile_size_px)
    y_max = np.clip(labels["y_px"] + labels["radius_px"], 0, tile_size_px)
    return x_min, y_min, x_max, y_max


def _visible_fraction(labels: pd.DataFrame, tile_size_px: int) -> np.ndarray:
    """Share of each crater's box that lies inside the tile (0 = outside, 1 = whole)."""
    x_min, y_min, x_max, y_max = _clipped_box_px(labels, tile_size_px)
    full_area_px2 = (2 * labels["radius_px"]) ** 2
    fraction = ((x_max - x_min) * (y_max - y_min) / full_area_px2).to_numpy()
    # Rounded so a whole crater is exactly 1.0, not 0.9999999999999996 from
    # floating-point noise (which would count it as "clipped").
    return np.round(fraction, 6)


def yolo_lines(labels: pd.DataFrame, tile_size_px: int) -> list[str]:
    """YOLO label lines for a tile: "class x_centre y_centre width height".

    Values are fractions of the tile size (0-1), boxes clipped to the tile,
    which is the format Ultralytics reads from labels/<image name>.txt.
    """
    x_min, y_min, x_max, y_max = _clipped_box_px(labels, tile_size_px)
    x_centre = (x_min + x_max) / 2 / tile_size_px
    y_centre = (y_min + y_max) / 2 / tile_size_px
    width = (x_max - x_min) / tile_size_px
    height = (y_max - y_min) / tile_size_px
    return [
        f"{CRATER_CLASS} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}"
        for xc, yc, w, h in zip(x_centre, y_centre, width, height, strict=True)
    ]


def parse_yolo_lines(lines: list[str]) -> np.ndarray:
    """YOLO label lines back to an (n, 5) array: class, x_centre, y_centre, width, height."""
    rows = [line.split() for line in lines if line.strip()]
    return np.array(rows, dtype=float).reshape(-1, 5)
