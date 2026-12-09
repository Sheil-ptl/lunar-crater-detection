"""Tests for tile labels (Robbins -> circles in tile pixels -> YOLO boxes) and writing them.

Craters are placed at chosen tile pixels (converted to lat/lon through the
tile's projection), so expected boxes are known exactly without the Robbins file.
"""

import numpy as np
import pandas as pd
import pytest

from craters.geo.crs import circle_lonlat, lonlat_to_pixel, pixel_to_lonlat
from craters.geo.local import local_crs, tile_transform
from craters.tiling.labels import LABEL_COLUMNS, tile_labels, yolo_lines
from craters.tiling.write import read_tile_image, read_yolo_labels, write_tables, write_tile

TILE_SIZE_PX = 512
PIXEL_SIZE_M = 100.0
LABEL_MIN_KM, LABEL_MAX_KM = 1.0, 20.0
MIN_VISIBLE = 0.5


def _craters_at_pixels(lon_center_deg, lat_center_deg, x_px, y_px, diameter_km):
    """Crater-schema table with craters centred on the given tile pixels."""
    crs = local_crs(lon_center_deg, lat_center_deg)
    lon_deg, lat_deg = pixel_to_lonlat(
        crs,
        tile_transform(TILE_SIZE_PX, PIXEL_SIZE_M),
        np.asarray(x_px, float),
        np.asarray(y_px, float),
    )
    n = len(x_px)
    return pd.DataFrame(
        {
            "lat_deg": lat_deg,
            "lon_deg": lon_deg,
            "diameter_km": np.asarray(diameter_km, float),
            "score": 1.0,
            "source": "test",
            "crater_id": [f"T{i:03d}" for i in range(n)],
        }
    )


def _labels(craters, lon_center_deg, lat_center_deg):
    return tile_labels(
        craters,
        lon_center_deg,
        lat_center_deg,
        TILE_SIZE_PX,
        PIXEL_SIZE_M,
        LABEL_MIN_KM,
        LABEL_MAX_KM,
        MIN_VISIBLE,
    )


def test_crater_at_centre_gives_centred_100px_box():
    craters = _craters_at_pixels(-20.0, 10.0, [256.0], [256.0], [10.0])
    labels, n_dropped = _labels(craters, -20.0, 10.0)

    assert list(labels.columns) == LABEL_COLUMNS
    assert n_dropped == 0
    assert labels.loc[0, "x_px"] == pytest.approx(256.0, abs=1e-6)
    assert labels.loc[0, "y_px"] == pytest.approx(256.0, abs=1e-6)
    assert labels.loc[0, "radius_px"] == pytest.approx(50.0)  # 10 km at 100 m/px = 100 px across
    assert yolo_lines(labels, TILE_SIZE_PX) == ["0 0.500000 0.500000 0.195312 0.195312"]


def test_size_range_is_inclusive_and_enforced():
    craters = _craters_at_pixels(
        0.0, 0.0, [100, 200, 300, 400], [256, 256, 256, 256], [0.99, 1.0, 20.0, 20.01]
    )
    labels, _ = _labels(craters, 0.0, 0.0)
    assert sorted(labels["diameter_km"]) == [1.0, 20.0]


def test_edge_craters_kept_if_at_least_half_visible():
    # 10 km craters (r = 50 px) centred just inside the left edge (50.5% of the
    # box inside), just outside it (48%), and fully outside the tile. Not exactly
    # on the edge: at x = 0 the projection round trip lands a hair either side.
    craters = _craters_at_pixels(0.0, 0.0, [0.5, -2.0, -60.0], [256, 256, 256], [10, 10, 10])
    labels, n_dropped = _labels(craters, 0.0, 0.0)

    assert list(labels["crater_id"]) == ["T000"]
    assert labels.loc[0, "visible_fraction"] == pytest.approx(0.505, abs=1e-6)
    assert n_dropped == 1  # the one just outside; the fully-outside one isn't "partial"


def test_yolo_box_is_clipped_to_tile():
    # Centre 10 px from the left edge, r = 50 px: box runs from -40 px, clipped to 0..60.
    craters = _craters_at_pixels(0.0, 0.0, [10.0], [256.0], [10.0])
    labels, _ = _labels(craters, 0.0, 0.0)
    class_id, x_c, y_c, width, height = (
        float(v) for v in yolo_lines(labels, TILE_SIZE_PX)[0].split()
    )

    assert class_id == 0
    assert x_c == pytest.approx(30 / 512, abs=1e-6)
    assert width == pytest.approx(60 / 512, abs=1e-6)
    assert y_c == pytest.approx(0.5, abs=1e-6)
    assert height == pytest.approx(100 / 512, abs=1e-6)


def test_label_round_trip_to_lonlat():
    # Label position -> lat/lon through the tile's projection must give back the
    # Robbins position: this is the path detections take into the catalog.
    rng = np.random.default_rng(0)
    craters = _craters_at_pixels(
        10.0, 55.0, rng.uniform(60, 450, 200), rng.uniform(60, 450, 200), rng.uniform(1, 20, 200)
    )
    labels, _ = _labels(craters, 10.0, 55.0)
    assert len(labels) == 200

    crs = local_crs(10.0, 55.0)
    lon_back, lat_back = pixel_to_lonlat(
        crs, tile_transform(TILE_SIZE_PX, PIXEL_SIZE_M), labels["x_px"], labels["y_px"]
    )
    np.testing.assert_allclose(lon_back, labels["lon_deg"], atol=1e-9)
    np.testing.assert_allclose(lat_back, labels["lat_deg"], atol=1e-9)


def test_box_matches_projected_outline():
    # centre ± radius should equal the bounding box of the crater's true outline
    # (projected point by point), even at 55°N and away from the tile centre.
    craters = _craters_at_pixels(10.0, 55.0, [420.0], [90.0], [18.0])
    labels, _ = _labels(craters, 10.0, 55.0)
    lon_deg, lat_deg = circle_lonlat(labels.loc[0, "lon_deg"], labels.loc[0, "lat_deg"], 9.0, 721)
    x_px, y_px = lonlat_to_pixel(
        local_crs(10.0, 55.0), tile_transform(TILE_SIZE_PX, PIXEL_SIZE_M), lon_deg, lat_deg
    )
    row = labels.loc[0]
    assert x_px.min() == pytest.approx(row.x_px - row.radius_px, abs=0.05)
    assert x_px.max() == pytest.approx(row.x_px + row.radius_px, abs=0.05)
    assert y_px.min() == pytest.approx(row.y_px - row.radius_px, abs=0.05)
    assert y_px.max() == pytest.approx(row.y_px + row.radius_px, abs=0.05)


def test_tile_on_180_line_finds_craters_on_both_sides():
    # Tile centred at 179.9°E: pixel 100 is west of the line, pixel 400 is east of
    # it (longitude around -179.6°). Both must be labelled.
    craters = _craters_at_pixels(179.9, -30.0, [100.0, 400.0], [256.0, 256.0], [5.0, 5.0])
    assert (craters["lon_deg"] < 0).sum() == 1  # really on both sides
    labels, _ = _labels(craters, 179.9, -30.0)
    assert sorted(labels["crater_id"]) == ["T000", "T001"]


def test_crater_far_away_is_ignored():
    craters = _craters_at_pixels(0.0, 0.0, [256.0], [256.0], [5.0])
    craters["lon_deg"] += 30.0
    labels, n_dropped = _labels(craters, 0.0, 0.0)
    assert labels.empty and n_dropped == 0


def test_write_and_read_back(tmp_path):
    craters = _craters_at_pixels(0.0, 0.0, [256.0, 10.0], [256.0, 300.0], [10.0, 4.0])
    labels, _ = _labels(craters, 0.0, 0.0)
    image = np.random.default_rng(0).integers(1, 256, (TILE_SIZE_PX, TILE_SIZE_PX), dtype=np.uint8)
    lines = yolo_lines(labels, TILE_SIZE_PX)

    write_tile(tmp_path, "r+000_c000", image, lines)
    write_tile(tmp_path, "r+000_c001", image, [])  # a tile with no craters
    write_tables(tmp_path, pd.DataFrame({"tile_id": ["r+000_c000"]}), labels.assign(tile_id="x"))

    np.testing.assert_array_equal(read_tile_image(tmp_path, "r+000_c000"), image)  # lossless
    expected = np.array([[float(v) for v in line.split()] for line in lines])
    np.testing.assert_allclose(read_yolo_labels(tmp_path, "r+000_c000"), expected)
    assert read_yolo_labels(tmp_path, "r+000_c001").shape == (0, 5)
    assert (tmp_path / "tiles.csv").exists() and (tmp_path / "craters.csv").exists()
