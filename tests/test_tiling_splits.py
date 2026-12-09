"""Tests for the train/val/test split: band layout, no shared pixels, latitude limit, fast path."""

import numpy as np
import pytest
from shapely.geometry import Polygon

from craters.tiling.grid import tile_footprint_lonlat, tile_grid
from craters.tiling.splits import _inside_band, assign_splits, split_bands

TILE_SIZE_PX = 512
PIXEL_SIZE_M = 100.0
LAT_LIMIT_DEG = 60.0
HELD_OUT = {"val": [[-65.0, -40.0]], "test": [[20.0, 45.0]]}


def _grid(lon_min, lon_max, lat_min, lat_max):
    return tile_grid(lon_min, lon_max, lat_min, lat_max, TILE_SIZE_PX, PIXEL_SIZE_M, 0.5)


def _footprint(tile, n_per_edge=20):
    return tile_footprint_lonlat(
        tile.lon_center_deg, tile.lat_center_deg, TILE_SIZE_PX, PIXEL_SIZE_M, n_per_edge
    )


def test_train_is_everything_else_including_across_180():
    bands = split_bands(HELD_OUT)
    assert bands["val"] == [(-65.0, 25.0)]
    assert bands["test"] == [(20.0, 25.0)]
    # Gaps going east: -40 -> 20, and 45 -> 295 (= -65 + 360) across ±180.
    assert bands["train"] == [(-40.0, 60.0), (45.0, 250.0)]
    total_deg = sum(width for split in bands.values() for _, width in split)
    assert total_deg == 360.0


@pytest.mark.parametrize(
    "held_out",
    [
        {"val": [[-65, -40]], "test": [[-50, -30]]},  # overlap
        {"val": [[40, 20]]},  # backwards
        {"test": [[170, 190]]},  # outside -180..180
        {},  # nothing held out
    ],
)
def test_bad_bands_are_rejected(held_out):
    with pytest.raises(ValueError):
        split_bands(held_out)


def test_inside_band_works_across_180():
    assert _inside_band(np.array([176.0, 179.9, -179.0]), 175.0, 10.0)
    assert not _inside_band(np.array([176.0, -174.0]), 175.0, 10.0)


def test_tiles_in_different_splits_share_no_ground():
    # Tiles around the val/train edge at -40°: build every kept tile's outline
    # and check no two tiles from different splits overlap.
    grid = assign_splits(
        _grid(-44.0, -36.0, -3.0, 3.0), split_bands(HELD_OUT), TILE_SIZE_PX, PIXEL_SIZE_M, 60.0
    )
    kept = grid[grid["split"] != ""]
    assert set(kept["split"]) == {"val", "train"}
    assert (grid["drop_reason"] == "boundary").sum() > 0

    polygons = {
        tile.tile_id: (tile.split, Polygon(np.column_stack(_footprint(tile))))
        for tile in kept.itertuples()
    }
    for id_a, (split_a, poly_a) in polygons.items():
        for id_b, (split_b, poly_b) in polygons.items():
            if split_a != split_b:
                assert poly_a.intersection(poly_b).area == pytest.approx(0.0, abs=1e-12), (
                    f"{id_a} ({split_a}) overlaps {id_b} ({split_b})"
                )


def test_kept_tiles_lie_inside_their_band_and_latitude_limit():
    bands = split_bands(HELD_OUT)
    grid = assign_splits(_grid(15.0, 50.0, 56.0, 61.0), bands, TILE_SIZE_PX, PIXEL_SIZE_M, 60.0)
    for tile in grid.itertuples():
        lon_deg, lat_deg = _footprint(tile)
        reaches_past_limit = np.abs(lat_deg).max() > LAT_LIMIT_DEG
        assert (tile.drop_reason == "latitude") == reaches_past_limit
        if tile.split:
            assert any(_inside_band(lon_deg, start, width) for start, width in bands[tile.split])


def test_fast_path_matches_exact_footprint_test():
    # assign_splits skips the footprint projection for tiles clearly inside a
    # band. Compare against deciding every tile from its exact footprint.
    bands = split_bands(HELD_OUT)
    grid = _grid(-70.0, -35.0, 50.0, 61.0)  # band edges and the latitude limit
    fast = assign_splits(grid, bands, TILE_SIZE_PX, PIXEL_SIZE_M, LAT_LIMIT_DEG)

    for tile, fast_split in zip(grid.itertuples(), fast["split"], strict=True):
        lon_deg, lat_deg = _footprint(tile, n_per_edge=4)
        if np.abs(lat_deg).max() > LAT_LIMIT_DEG:
            expected = ""
        else:
            homes = [s for s in bands for b in bands[s] if _inside_band(lon_deg, *b)]
            expected = homes[0] if homes else ""
        assert fast_split == expected, tile.tile_id


def test_tile_on_180_line_goes_to_train():
    # With the held-out bands nowhere near ±180, train wraps across it.
    grid = assign_splits(
        _grid(-180.0, 180.0, -0.5, 0.5), split_bands(HELD_OUT), TILE_SIZE_PX, PIXEL_SIZE_M, 60.0
    )
    near_180 = grid[grid["lon_center_deg"].abs() > 179.0]
    assert len(near_180) == 2
    assert (near_180["split"] == "train").all()
