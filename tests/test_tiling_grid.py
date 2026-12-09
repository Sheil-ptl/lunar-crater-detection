"""Tests for the global tile grid: spacing, stable IDs, wrap at ±180°, and crater coverage."""

import math

import numpy as np
import pytest

from craters.geo.crs import circle_lonlat, lonlat_to_pixel, moon_geod, moon_radius_m
from craters.geo.local import local_crs, tile_transform
from craters.tiling.grid import tile_footprint_lonlat, tile_grid, tile_stride_m

# Phase 1 settings (configs/base.yaml).
TILE_SIZE_PX = 512
PIXEL_SIZE_M = 100.0
OVERLAP = 0.5
STRIDE_M = 25_600.0
# Phase 1 size cap: the largest crater that must fit whole in some tile.
MAX_CRATER_KM = 20.0


def _grid(lon_min, lon_max, lat_min, lat_max):
    return tile_grid(lon_min, lon_max, lat_min, lat_max, TILE_SIZE_PX, PIXEL_SIZE_M, OVERLAP)


def test_stride_is_half_a_tile():
    assert tile_stride_m(TILE_SIZE_PX, PIXEL_SIZE_M, OVERLAP) == STRIDE_M


@pytest.mark.parametrize("bad_overlap", [-0.1, 1.0])
def test_bad_overlap_is_rejected(bad_overlap):
    with pytest.raises(ValueError):
        tile_stride_m(TILE_SIZE_PX, PIXEL_SIZE_M, bad_overlap)


def test_bad_region_is_rejected():
    with pytest.raises(ValueError):
        _grid(10.0, -10.0, 0.0, 5.0)  # lon_min > lon_max (crossing ±180 not supported)


def test_rows_are_one_stride_apart_north_south():
    grid = _grid(-1.0, 1.0, -5.0, 60.0)
    lat_rows = np.sort(grid["lat_center_deg"].unique())
    _, _, step_m = moon_geod().inv(
        np.zeros(len(lat_rows) - 1), lat_rows[:-1], np.zeros(len(lat_rows) - 1), lat_rows[1:]
    )
    np.testing.assert_allclose(step_m, STRIDE_M, rtol=1e-9)
    assert 0.0 in lat_rows  # row 0 is on the equator


@pytest.mark.parametrize("lat_deg", [0.0, 30.0, -45.0, 60.0])
def test_tiles_in_a_row_are_at_most_one_stride_apart(lat_deg):
    grid = _grid(-20.0, 20.0, lat_deg - 0.3, lat_deg + 0.3)
    for _, row in grid.groupby("row"):
        lon_deg = row["lon_center_deg"].to_numpy()
        lat_deg_row = row["lat_center_deg"].to_numpy()
        _, _, step_m = moon_geod().inv(lon_deg[:-1], lat_deg_row[:-1], lon_deg[1:], lat_deg_row[1:])
        # Never more than a stride (so the overlap is never less than 50%), and
        # rounding the tile count up shouldn't make tiles much closer either.
        assert np.all(step_m <= STRIDE_M)
        assert np.all(step_m > 0.99 * STRIDE_M)


def test_same_tile_gets_same_id_whichever_region_is_asked_for():
    big = _grid(-30.0, 0.0, -10.0, 20.0).set_index("tile_id")
    small = _grid(-17.3, -12.9, 3.1, 7.7).set_index("tile_id")
    assert len(small) > 0
    assert set(small.index) <= set(big.index)
    np.testing.assert_array_equal(
        small[["lon_center_deg", "lat_center_deg"]].to_numpy(),
        big.loc[small.index, ["lon_center_deg", "lat_center_deg"]].to_numpy(),
    )


def test_tile_ids_are_unique():
    grid = _grid(-180.0, 180.0, -3.0, 3.0)
    assert grid["tile_id"].is_unique


@pytest.mark.parametrize("lat_deg", [0.0, 59.5])
def test_row_wraps_evenly_at_180(lat_deg):
    # A whole row round the Moon: the gap from the last tile (just west of +180)
    # to the first tile (just east of -180) must equal every other gap.
    # Rows are 0.84° apart, so a ±0.5° window always contains one.
    grid = _grid(-180.0, 180.0, lat_deg - 0.5, lat_deg + 0.5)
    row = grid[grid["row"] == grid["row"].iloc[0]]
    lon_deg = row["lon_center_deg"].to_numpy()
    lat_row = row["lat_center_deg"].to_numpy()
    _, _, step_m = moon_geod().inv(lon_deg, lat_row, np.roll(lon_deg, -1), np.roll(lat_row, -1))
    np.testing.assert_allclose(step_m, step_m[0], rtol=1e-9)


@pytest.mark.parametrize("lat_center_deg", [0.0, 30.0, -45.0, 59.0])
def test_every_20km_crater_fits_whole_in_some_tile(lat_center_deg):
    # The reason for 50% overlap: a crater up to 20 km (200 px) must appear
    # whole in at least one tile, wherever it sits. Drop random 20 km craters
    # into a ~150 km box and check each one against every tile.
    half_box_deg = math.degrees(75_000 / moon_radius_m())
    lon_half_deg = half_box_deg / math.cos(math.radians(abs(lat_center_deg) + half_box_deg))
    box = (
        -lon_half_deg,
        lon_half_deg,
        lat_center_deg - half_box_deg,
        lat_center_deg + half_box_deg,
    )
    grid = _grid(*box)

    # Keep crater centres one stride inside the box: a crater near the edge is
    # (correctly) covered by a tile whose centre is outside this box.
    margin_deg = math.degrees(STRIDE_M / moon_radius_m())
    lon_margin_deg = margin_deg / math.cos(math.radians(abs(lat_center_deg) + half_box_deg))
    rng = np.random.default_rng(0)
    n_craters = 300
    crater_lon = rng.uniform(box[0] + lon_margin_deg, box[1] - lon_margin_deg, n_craters)
    crater_lat = rng.uniform(box[2] + margin_deg, box[3] - margin_deg, n_craters)

    outlines = [
        circle_lonlat(lon, lat, MAX_CRATER_KM / 2, n_points=32)
        for lon, lat in zip(crater_lon, crater_lat, strict=True)
    ]
    all_lon = np.concatenate([lon for lon, _ in outlines])
    all_lat = np.concatenate([lat for _, lat in outlines])

    fits_somewhere = np.zeros(n_craters, dtype=bool)
    transform = tile_transform(TILE_SIZE_PX, PIXEL_SIZE_M)
    for tile in grid.itertuples():
        crs = local_crs(tile.lon_center_deg, tile.lat_center_deg)
        x_px, y_px = lonlat_to_pixel(crs, transform, all_lon, all_lat)
        inside = (x_px >= 0) & (x_px <= TILE_SIZE_PX) & (y_px >= 0) & (y_px <= TILE_SIZE_PX)
        # A crater is whole in this tile if its entire rim outline is inside.
        fits_somewhere |= inside.reshape(n_craters, -1).all(axis=1)

    assert fits_somewhere.all(), f"{(~fits_somewhere).sum()} craters not whole in any tile"


def test_footprint_is_tile_sized_and_closed():
    lon_deg, lat_deg = tile_footprint_lonlat(-20.0, 10.0, TILE_SIZE_PX, PIXEL_SIZE_M)
    assert lon_deg[0] == pytest.approx(lon_deg[-1]) and lat_deg[0] == pytest.approx(lat_deg[-1])
    # Top edge, corner to corner, is 51.2 km of ground.
    _, _, top_m = moon_geod().inv(lon_deg[0], lat_deg[0], lon_deg[20], lat_deg[20])
    assert top_m == pytest.approx(TILE_SIZE_PX * PIXEL_SIZE_M, rel=1e-3)
