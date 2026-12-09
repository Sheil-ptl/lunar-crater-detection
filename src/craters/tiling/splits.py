"""Assign tiles to train / val / test by longitude band, so neighbouring tiles can't leak.

Neighbouring tiles share half their pixels. If one were in train and its
neighbour in test, the model would already have seen half the test tile. So:

- val and test are a few longitude bands each (configs/splits.yaml); train is
  everything else, all the way round the Moon.
- A tile belongs to a split only if its whole footprint lies inside one of
  that split's bands. Tiles from different splits therefore can't share a
  single pixel. Tiles straddling a band edge are dropped ("boundary").
- Tiles that reach past the latitude limit (±60° in Phases 1-2) are dropped
  ("latitude"): the limit applies to every pixel, not just the centre.
"""

import logging
import math

import numpy as np
import pandas as pd

from craters.geo.crs import moon_radius_m
from craters.tiling.grid import tile_footprint_lonlat

logger = logging.getLogger(__name__)

SPLITS = ("train", "val", "test")
# Points per tile edge used to test whether a footprint fits in a band. The
# extreme longitudes are at the corners, so a few points per edge is plenty.
_FOOTPRINT_POINTS_PER_EDGE = 4


def split_bands(held_out: dict[str, list[list[float]]]) -> dict[str, list[tuple[float, float]]]:
    """Longitude bands for every split, as (start_deg, width_deg) going east.

    held_out gives the val and test bands as [[lon_min, lon_max], ...] in
    -180..180. Train gets the gaps between them, including the one across ±180.
    Raises ValueError if bands are malformed or overlap.
    """
    bands = {"train": [], "val": [], "test": []}
    edges = []
    for split in ("val", "test"):
        for lon_min, lon_max in held_out.get(split, []):
            if not -180.0 <= lon_min < lon_max <= 180.0:
                raise ValueError(f"{split} band [{lon_min}, {lon_max}] must be inside -180..180")
            bands[split].append((float(lon_min), float(lon_max - lon_min)))
            edges.append((float(lon_min), float(lon_max), split))
    if not edges:
        raise ValueError("need at least one val or test band")

    # Train = the gaps between held-out bands, walking east round the circle.
    edges.sort()
    for (_, end, split), (next_start, _, next_split) in zip(
        edges, edges[1:] + [(edges[0][0] + 360.0, None, edges[0][2])], strict=True
    ):
        if next_start < end:
            raise ValueError(f"{split} and {next_split} bands overlap at lon {next_start}")
        if next_start > end:
            bands["train"].append((end, next_start - end))
    return bands


def _inside_band(lon_deg: np.ndarray, start_deg: float, width_deg: float) -> bool:
    """True if every longitude lies in the band from start_deg going width_deg east.

    Measuring each point's distance east of the band start, modulo 360, makes
    bands that cross ±180 (like the train band from 175°E to 65°W) work too.
    """
    east_of_start_deg = (lon_deg - start_deg) % 360.0
    return bool(np.all(east_of_start_deg <= width_deg))


def assign_splits(
    grid: pd.DataFrame,
    bands: dict[str, list[tuple[float, float]]],
    tile_size_px: int,
    pixel_size_m: float,
    lat_limit_deg: float,
) -> pd.DataFrame:
    """Add `split` (train/val/test, or "" if dropped) and `drop_reason` columns to a tile grid.

    drop_reason is "" for kept tiles, "latitude" for tiles reaching past
    ±lat_limit_deg, and "boundary" for tiles straddling a band edge.
    """
    # Shortcut for speed: projecting every footprint takes ~7 ms per tile (~6 min
    # for the full set). Most tiles sit far from any band edge and from the
    # latitude limit, which a generous box around the centre shows without
    # projecting. Only tiles that box can't settle get the exact footprint test.
    half_diagonal_m = math.sqrt(2) * tile_size_px * pixel_size_m / 2
    half_diagonal_deg = math.degrees(half_diagonal_m / moon_radius_m())

    split_col, reason_col = [], []
    for tile in grid.itertuples():
        lat_reach_deg = abs(tile.lat_center_deg) + half_diagonal_deg
        if lat_reach_deg < min(lat_limit_deg, 89.0):
            # East-west half-width of the box, using the most poleward latitude
            # the tile reaches (where a degree of longitude is shortest).
            lon_half_deg = half_diagonal_deg / math.cos(math.radians(lat_reach_deg))
            box_lon_deg = np.array(
                [tile.lon_center_deg - lon_half_deg, tile.lon_center_deg + lon_half_deg]
            )
            box_home = [
                split
                for split in SPLITS
                for start_deg, width_deg in bands[split]
                if _inside_band(box_lon_deg, start_deg, width_deg)
            ]
            if box_home:
                split_col.append(box_home[0])
                reason_col.append("")
                continue

        lon_deg, lat_deg = tile_footprint_lonlat(
            tile.lon_center_deg,
            tile.lat_center_deg,
            tile_size_px,
            pixel_size_m,
            n_per_edge=_FOOTPRINT_POINTS_PER_EDGE,
        )
        if np.abs(lat_deg).max() > lat_limit_deg:
            split_col.append("")
            reason_col.append("latitude")
            continue
        home = [
            split
            for split in SPLITS
            for start_deg, width_deg in bands[split]
            if _inside_band(lon_deg, start_deg, width_deg)
        ]
        # Bands don't overlap, so a footprint fits inside at most one.
        split_col.append(home[0] if home else "")
        reason_col.append("" if home else "boundary")

    result = grid.assign(split=split_col, drop_reason=reason_col)
    counts = result["split"].replace("", "dropped").value_counts().to_dict()
    logger.info("Split assignment: %s", counts)
    return result
