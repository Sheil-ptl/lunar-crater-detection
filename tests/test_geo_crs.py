"""Tests for lat/lon <-> map <-> pixel conversion, using the WAC mosaic's real geometry.

The CRS and transform below are copied from the WAC GeoTIFF header, so these
tests check the exact grid we read from, without needing the 6 GB file.
"""

import numpy as np
import pytest
from affine import Affine
from pyproj import CRS

from craters.geo.crs import (
    circle_lonlat,
    lonlat_to_pixel,
    moon_geod,
    moon_radius_m,
    pixel_to_lonlat,
    walk_east_lonlat,
)

WAC_CRS = CRS.from_wkt(
    'PROJCS["SimpleCylindrical MOON",GEOGCS["GCS_MOON",DATUM["D_MOON",'
    'SPHEROID["MOON",1737400,0]],PRIMEM["Reference_Meridian",0],'
    'UNIT["degree",0.0174532925199433]],PROJECTION["Equirectangular"],'
    'PARAMETER["standard_parallel_1",0],PARAMETER["central_meridian",0],'
    'PARAMETER["false_easting",0],PARAMETER["false_northing",0],UNIT["metre",1]]'
)
WAC_TRANSFORM = Affine(100.0, 0.0, -5458203.0763469, 0.0, -100.0, 2729101.53817345)
WAC_WIDTH_PX, WAC_HEIGHT_PX = 109164, 54582


def test_moon_radius_from_iau():
    # IAU 2015 mean radius of the Moon; also the radius the WAC mosaic uses.
    assert moon_radius_m() == 1737400.0


def test_lonlat_origin_is_mosaic_centre():
    x_px, y_px = lonlat_to_pixel(WAC_CRS, WAC_TRANSFORM, 0.0, 0.0)
    assert x_px == pytest.approx(WAC_WIDTH_PX / 2, abs=0.1)
    assert y_px == pytest.approx(WAC_HEIGHT_PX / 2, abs=0.1)


@pytest.mark.parametrize(
    ("lon_deg", "lat_deg", "x_expected_px", "y_expected_px"),
    [
        (-180.0, 90.0, 0, 0),  # top-left corner of the mosaic
        (180.0, -90.0, WAC_WIDTH_PX, WAC_HEIGHT_PX),  # bottom-right corner
        (-180.0, -90.0, 0, WAC_HEIGHT_PX),  # bottom-left: rows grow downward
    ],
)
def test_lonlat_corners_hit_mosaic_edges(lon_deg, lat_deg, x_expected_px, y_expected_px):
    x_px, y_px = lonlat_to_pixel(WAC_CRS, WAC_TRANSFORM, lon_deg, lat_deg)
    # The header's origin is ~6 m (0.06 px) off a round number, hence the tolerance.
    assert x_px == pytest.approx(x_expected_px, abs=0.1)
    assert y_px == pytest.approx(y_expected_px, abs=0.1)


def test_pixel_lonlat_round_trip():
    rng = np.random.default_rng(0)
    lon_deg = rng.uniform(-180, 180, 1000)
    lat_deg = rng.uniform(-60, 60, 1000)

    x_px, y_px = lonlat_to_pixel(WAC_CRS, WAC_TRANSFORM, lon_deg, lat_deg)
    lon_back_deg, lat_back_deg = pixel_to_lonlat(WAC_CRS, WAC_TRANSFORM, x_px, y_px)

    np.testing.assert_allclose(lon_back_deg, lon_deg, atol=1e-9)
    np.testing.assert_allclose(lat_back_deg, lat_deg, atol=1e-9)


def test_one_pixel_is_100_m_at_equator():
    # 100 m along the equator is (100 / R) radians of longitude.
    x0_px, _ = lonlat_to_pixel(WAC_CRS, WAC_TRANSFORM, 0.0, 0.0)
    x1_px, _ = lonlat_to_pixel(WAC_CRS, WAC_TRANSFORM, np.degrees(100.0 / moon_radius_m()), 0.0)
    assert x1_px - x0_px == pytest.approx(1.0, abs=1e-9)


def test_circle_points_are_radius_away_from_centre():
    lon_deg, lat_deg = circle_lonlat(-20.0, 10.0, radius_km=5.0, n_points=16)
    _, _, dist_m = moon_geod().inv(np.full(16, -20.0), np.full(16, 10.0), lon_deg, lat_deg)
    np.testing.assert_allclose(dist_m, 5000.0, rtol=1e-9)


def test_circle_is_wider_in_longitude_away_from_equator():
    # At 60 deg latitude, 1 deg of longitude is half as long, so the outline
    # spans about twice as many degrees east-west as north-south.
    lon_deg, lat_deg = circle_lonlat(0.0, 60.0, radius_km=10.0, n_points=361)
    ratio = (lon_deg.max() - lon_deg.min()) / (lat_deg.max() - lat_deg.min())
    assert ratio == pytest.approx(2.0, rel=0.01)


def test_walk_east_at_equator():
    # Walking a quarter of the circumference along the equator reaches 90 deg E.
    quarter_km = np.pi * moon_radius_m() / 2 / 1000
    assert walk_east_lonlat(0.0, 0.0, quarter_km) == pytest.approx(90.0)
