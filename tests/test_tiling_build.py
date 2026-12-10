"""Tests for building a tile set: outputs, parallel = serial, resume, settings check.

Runs on a small synthetic global mosaic (WAC projection, ~2 km/px) and made-up
craters, with small 64 px tiles at 1 km/px, so it's fast and needs no download.
"""

import os

import numpy as np
import pandas as pd
import pytest
import rasterio
import yaml
from affine import Affine

from craters.geo.crs import moon_radius_m
from craters.tiling.build import TileSettings, build_tile_set
from craters.tiling.grid import tile_grid
from craters.tiling.labels import tile_labels

SETTINGS = TileSettings(
    tile_size_px=64,
    pixel_size_m=1000.0,
    resampling="bilinear",
    label_min_km=1.0,
    label_max_km=20.0,
    min_visible_fraction=0.5,
)
BANDS = {"val": [[0.0, 10.0]]}  # only saved with the set; the test grid sets splits directly
WAC_CRS_WKT = (
    'PROJCS["SimpleCylindrical MOON",GEOGCS["GCS_MOON",DATUM["D_MOON",'
    'SPHEROID["MOON",1737400,0]],PRIMEM["Reference_Meridian",0],'
    'UNIT["degree",0.0174532925199433]],PROJECTION["Equirectangular"],'
    'PARAMETER["standard_parallel_1",0],PARAMETER["central_meridian",0],'
    'PARAMETER["false_easting",0],PARAMETER["false_northing",0],UNIT["metre",1]]'
)


@pytest.fixture(scope="module")
def mosaic_path(tmp_path_factory):
    """A synthetic global mosaic GeoTIFF on disk, random texture, no no-data pixels."""
    width_px = 5458
    height_px = width_px // 2
    half_circumference_m = np.pi * moon_radius_m()
    pixel_m = 2 * half_circumference_m / width_px
    transform = Affine(pixel_m, 0.0, -half_circumference_m, 0.0, -pixel_m, half_circumference_m / 2)
    image = np.random.default_rng(0).integers(1, 256, (height_px, width_px), dtype=np.uint8)

    path = tmp_path_factory.mktemp("mosaic") / "synthetic_wac.tif"
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=width_px,
        height=height_px,
        count=1,
        dtype="uint8",
        crs=WAC_CRS_WKT,
        transform=transform,
        nodata=0,
    ) as dst:
        dst.write(image, 1)
    return path


@pytest.fixture(scope="module")
def craters():
    rng = np.random.default_rng(1)
    n = 400
    return pd.DataFrame(
        {
            "lat_deg": rng.uniform(-3.5, 3.5, n),
            "lon_deg": rng.uniform(-6.5, 6.5, n),
            "diameter_km": rng.uniform(0.5, 25.0, n),  # some outside the 1-20 km range
            "score": 1.0,
            "source": "test",
            "crater_id": [f"C{i:04d}" for i in range(n)],
        }
    )


@pytest.fixture(scope="module")
def grid():
    tiles = tile_grid(-6.0, 6.0, -3.0, 3.0, SETTINGS.tile_size_px, SETTINGS.pixel_size_m, 0.5)
    # Split by side of lon 0 (the band rule itself is tested in test_tiling_splits).
    return tiles.assign(split=np.where(tiles["lon_center_deg"] < 0, "train", "val"))


def _build(grid, craters, set_dir, mosaic_path, **kwargs):
    return build_tile_set(
        grid, craters, set_dir, SETTINGS, BANDS, mosaic_path=mosaic_path, **kwargs
    )


def test_build_writes_everything(tmp_path, grid, craters, mosaic_path):
    summary = _build(grid, craters, tmp_path, mosaic_path)

    for tile_id in grid["tile_id"]:
        assert (tmp_path / "images" / f"{tile_id}.png").exists()
        assert (tmp_path / "labels" / f"{tile_id}.txt").exists()

    tiles = pd.read_parquet(tmp_path / "tiles.parquet")
    assert sorted(tiles["tile_id"]) == sorted(grid["tile_id"])
    assert not tiles["has_nodata"].any()

    # Labels match what tile_labels gives for each tile directly.
    labels = pd.read_parquet(tmp_path / "craters.parquet")
    for tile in grid.itertuples():
        expected, _ = tile_labels(
            craters,
            tile.lon_center_deg,
            tile.lat_center_deg,
            SETTINGS.tile_size_px,
            SETTINGS.pixel_size_m,
            SETTINGS.label_min_km,
            SETTINGS.label_max_km,
            SETTINGS.min_visible_fraction,
        )
        got = labels[labels["tile_id"] == tile.tile_id]
        assert sorted(got["crater_id"]) == sorted(expected["crater_id"])
    assert labels["diameter_km"].between(1.0, 20.0).all()

    # Split lists + Ultralytics dataset file.
    train_lines = (tmp_path / "train.txt").read_text(encoding="utf-8").splitlines()
    assert len(train_lines) == (grid["split"] == "train").sum() == summary["tiles"]["train"]
    assert all(line.startswith("./images/") and line.endswith(".png") for line in train_lines)
    assert (tmp_path / "test.txt").read_text(encoding="utf-8") == ""  # no test tiles here
    dataset = yaml.safe_load((tmp_path / "dataset.yaml").read_text(encoding="utf-8"))
    assert dataset["train"] == "train.txt" and dataset["names"] == {0: "crater"}


def test_parallel_build_matches_serial(tmp_path, grid, craters, mosaic_path):
    _build(grid, craters, tmp_path / "serial", mosaic_path, n_workers=1)
    _build(grid, craters, tmp_path / "parallel", mosaic_path, n_workers=2)

    def table(set_name, name, key):
        df = pd.read_parquet(tmp_path / set_name / name)
        return df.sort_values(key, ignore_index=True)

    pd.testing.assert_frame_equal(
        table("serial", "tiles.parquet", "tile_id"), table("parallel", "tiles.parquet", "tile_id")
    )
    pd.testing.assert_frame_equal(
        table("serial", "craters.parquet", ["tile_id", "crater_id"]),
        table("parallel", "craters.parquet", ["tile_id", "crater_id"]),
    )


def test_resume_redoes_only_unfinished_rows(tmp_path, grid, craters, mosaic_path):
    _build(grid, craters, tmp_path, mosaic_path)
    rows = sorted(grid["row"].unique())
    redo_row, keep_row = rows[0], rows[-1]

    # Pretend the run stopped before redo_row finished: its "done" marker is missing.
    (tmp_path / "parts" / f"row{redo_row:+04d}_tiles.parquet").unlink()
    kept_tile = grid.loc[grid["row"] == keep_row, "tile_id"].iloc[0]
    redo_tile = grid.loc[grid["row"] == redo_row, "tile_id"].iloc[0]
    for tile_id in (kept_tile, redo_tile):
        os.utime(tmp_path / "images" / f"{tile_id}.png", (0, 0))  # mark as "old"

    _build(grid, craters, tmp_path, mosaic_path, resume=True)

    assert (tmp_path / "images" / f"{kept_tile}.png").stat().st_mtime == 0  # skipped
    assert (tmp_path / "images" / f"{redo_tile}.png").stat().st_mtime > 0  # rebuilt
    assert len(pd.read_parquet(tmp_path / "tiles.parquet")) == len(grid)


def test_resume_with_different_settings_is_refused(tmp_path, grid, craters, mosaic_path):
    _build(grid, craters, tmp_path, mosaic_path)
    other = TileSettings(**{**SETTINGS.__dict__, "min_visible_fraction": 0.3})
    with pytest.raises(ValueError, match="different settings"):
        build_tile_set(grid, craters, tmp_path, other, BANDS, mosaic_path=mosaic_path, resume=True)


def test_grid_with_dropped_tiles_is_refused(tmp_path, grid, craters, mosaic_path):
    bad = grid.assign(split=["train"] * (len(grid) - 1) + [""])
    with pytest.raises(ValueError, match="kept tiles"):
        _build(bad, craters, tmp_path, mosaic_path)
