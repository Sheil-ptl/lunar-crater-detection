"""Tests for the local (per-tile) stereographic projection and tile reprojection.

The reprojection tests use a small synthetic global mosaic with the WAC's
projection, so they run without the 6 GB file.
"""

import numpy as np
import pytest
from affine import Affine
from pyproj import CRS
from rasterio.io import MemoryFile

from craters.geo.crs import (
    circle_lonlat,
    lonlat_to_pixel,
    moon_geod,
    moon_radius_m,
    pixel_to_lonlat,
)
from craters.geo.local import (
    NODATA,
    SEAM_FILL_MAX_PX,
    fill_small_gaps,
    local_crs,
    reproject_tile,
    tile_transform,
)

# Same grid as the real Phase 1 tiles (configs/base.yaml).
TILE_SIZE_PX = 512
PIXEL_SIZE_M = 100.0

# Tile centres from the equator to the ±60° limit, plus one straddling lon ±180.
CENTERS = [(0.0, 0.0), (-20.0, 10.0), (45.0, -30.0), (10.0, 55.0), (120.0, 60.0), (179.9, -60.0)]


def _tile_grid(lon_center_deg, lat_center_deg):
    return local_crs(lon_center_deg, lat_center_deg), tile_transform(TILE_SIZE_PX, PIXEL_SIZE_M)


@pytest.mark.parametrize(("lon_center_deg", "lat_center_deg"), CENTERS)
def test_tile_centre_is_middle_pixel(lon_center_deg, lat_center_deg):
    crs, transform = _tile_grid(lon_center_deg, lat_center_deg)
    x_px, y_px = lonlat_to_pixel(crs, transform, lon_center_deg, lat_center_deg)
    assert x_px == pytest.approx(TILE_SIZE_PX / 2, abs=1e-6)
    assert y_px == pytest.approx(TILE_SIZE_PX / 2, abs=1e-6)


@pytest.mark.parametrize(("lon_center_deg", "lat_center_deg"), CENTERS)
def test_pixel_lonlat_round_trip(lon_center_deg, lat_center_deg):
    # pixel -> lon/lat -> pixel over a grid covering the whole tile, corners
    # included. Every detection takes this path on its way into the catalog.
    crs, transform = _tile_grid(lon_center_deg, lat_center_deg)
    x_px, y_px = np.meshgrid(np.linspace(0, TILE_SIZE_PX, 50), np.linspace(0, TILE_SIZE_PX, 50))

    lon_deg, lat_deg = pixel_to_lonlat(crs, transform, x_px.ravel(), y_px.ravel())
    x_back_px, y_back_px = lonlat_to_pixel(crs, transform, lon_deg, lat_deg)

    np.testing.assert_allclose(x_back_px, x_px.ravel(), atol=1e-6)
    np.testing.assert_allclose(y_back_px, y_px.ravel(), atol=1e-6)


@pytest.mark.parametrize(("lon_center_deg", "lat_center_deg"), CENTERS)
def test_pixels_are_100_m_everywhere_in_tile(lon_center_deg, lat_center_deg):
    # Ground distance between neighbouring pixel centres, east-west and
    # north-south, along the tile's middle row/column and its edges.
    crs, transform = _tile_grid(lon_center_deg, lat_center_deg)
    positions_px = np.arange(TILE_SIZE_PX) + 0.5
    for fixed_px in (0.5, TILE_SIZE_PX / 2, TILE_SIZE_PX - 0.5):
        fixed = np.full(TILE_SIZE_PX, fixed_px)
        for x_px, y_px in ((positions_px, fixed), (fixed, positions_px)):
            lon_deg, lat_deg = pixel_to_lonlat(crs, transform, x_px, y_px)
            _, _, step_m = moon_geod().inv(lon_deg[:-1], lat_deg[:-1], lon_deg[1:], lat_deg[1:])
            # Stereographic scale error is at most ~0.011%, at the tile corners.
            np.testing.assert_allclose(step_m, PIXEL_SIZE_M, rtol=2e-4)


def test_crater_is_round_in_tile_but_stretched_in_mosaic():
    # A 10 km crater at 55°N, off the tile centre so the test isn't trivially symmetric.
    lon_deg, lat_deg = circle_lonlat(10.3, 55.15, radius_km=5.0, n_points=721)

    crs, transform = _tile_grid(10.0, 55.0)
    x_px, y_px = lonlat_to_pixel(crs, transform, lon_deg, lat_deg)
    assert np.ptp(x_px) / np.ptp(y_px) == pytest.approx(1.0, abs=1e-4)  # round
    assert np.ptp(x_px) == pytest.approx(100.0, rel=1e-3)  # 10 km at 100 m/px

    # WAC pixels span equal degrees of lon and lat, so in the mosaic the same
    # crater is 1/cos(55°) ≈ 1.75x wider than tall.
    mosaic_ratio = np.ptp(lon_deg) / np.ptp(lat_deg)
    assert mosaic_ratio == pytest.approx(1 / np.cos(np.radians(55.15)), rel=1e-2)


# --- Reprojecting real pixels -------------------------------------------------

# Same CRS as the real WAC GeoTIFF header (equirectangular, 1737.4 km sphere).
WAC_CRS = CRS.from_wkt(
    'PROJCS["SimpleCylindrical MOON",GEOGCS["GCS_MOON",DATUM["D_MOON",'
    'SPHEROID["MOON",1737400,0]],PRIMEM["Reference_Meridian",0],'
    'UNIT["degree",0.0174532925199433]],PROJECTION["Equirectangular"],'
    'PARAMETER["standard_parallel_1",0],PARAMETER["central_meridian",0],'
    'PARAMETER["false_easting",0],PARAMETER["false_northing",0],UNIT["metre",1]]'
)
# A coarse global mosaic (~2 km/px instead of 100 m/px) so it fits in ~15 MB.
MOSAIC_WIDTH_PX = 5458
MOSAIC_HEIGHT_PX = MOSAIC_WIDTH_PX // 2
BACKGROUND = 100
DOT = 255
# Tiles for these tests: 128 px at 1 km/px, coarse to match the coarse mosaic.
SMALL_TILE_PX = 128
SMALL_PIXEL_M = 1000.0

# (tile centre, bright dot near it). The second tile straddles lon ±180: its
# centre is at 179.9°E and the dot just across the line at 179.8°W (a few mosaic
# pixels in from the edge, so the 3x3 block fits).
DOT_CASES = [((10.0, 55.0), (10.2, 55.1)), ((179.9, -59.9), (-179.8, -59.8))]


@pytest.fixture(scope="module")
def synthetic_mosaic():
    """Open synthetic global mosaic, with a 3x3 bright dot at each DOT_CASES position.

    Yields (dataset, dots) where dots[i] is the exact lon/lat of dot i's centre.
    """
    half_circumference_m = np.pi * moon_radius_m()
    pixel_m = 2 * half_circumference_m / MOSAIC_WIDTH_PX
    transform = Affine(pixel_m, 0.0, -half_circumference_m, 0.0, -pixel_m, half_circumference_m / 2)

    image = np.full((MOSAIC_HEIGHT_PX, MOSAIC_WIDTH_PX), BACKGROUND, dtype=np.uint8)
    dots = []
    for _, (lon_deg, lat_deg) in DOT_CASES:
        x_px, y_px = lonlat_to_pixel(WAC_CRS, transform, lon_deg, lat_deg)
        col, row = int(x_px), int(y_px)
        image[row - 1 : row + 2, col - 1 : col + 2] = DOT
        # The block is centred on the middle of pixel (col, row), not on the
        # requested point, so that's the position we expect to find again.
        dots.append(pixel_to_lonlat(WAC_CRS, transform, col + 0.5, row + 0.5))

    with MemoryFile() as memfile:
        with memfile.open(
            driver="GTiff",
            width=MOSAIC_WIDTH_PX,
            height=MOSAIC_HEIGHT_PX,
            count=1,
            dtype="uint8",
            crs=WAC_CRS.to_wkt(),
            transform=transform,
            nodata=NODATA,
        ) as dataset:
            dataset.write(image, 1)
        with memfile.open() as dataset:
            yield dataset, dots


@pytest.mark.parametrize("case", range(len(DOT_CASES)))
def test_reprojected_dot_lands_where_expected(synthetic_mosaic, case):
    dataset, dots = synthetic_mosaic
    lon_center_deg, lat_center_deg = DOT_CASES[case][0]
    dot_lon_deg, dot_lat_deg = dots[case]

    image, crs, transform = reproject_tile(
        dataset, lon_center_deg, lat_center_deg, SMALL_TILE_PX, SMALL_PIXEL_M, "bilinear"
    )

    # Whole tile filled (including across lon ±180), and away from the dot the
    # constant background comes through unchanged.
    assert image.shape == (SMALL_TILE_PX, SMALL_TILE_PX)
    assert np.all(image != NODATA)
    assert np.median(image) == BACKGROUND

    # Brightness-weighted centre of the dot vs where the projection says it is.
    weight = image.astype(float) - BACKGROUND
    rows, cols = np.indices(image.shape)
    found_x_px = np.sum(weight * (cols + 0.5)) / weight.sum()
    found_y_px = np.sum(weight * (rows + 0.5)) / weight.sum()
    expected_x_px, expected_y_px = lonlat_to_pixel(crs, transform, dot_lon_deg, dot_lat_deg)

    assert found_x_px == pytest.approx(expected_x_px, abs=0.5)
    assert found_y_px == pytest.approx(expected_y_px, abs=0.5)


# --- Filling thin gaps (the ±180° seam sliver) ---------------------------------


def test_thin_gap_is_filled_but_big_hole_is_left():
    # A tile with a 1 px no-data line (like the mosaic's seam sliver) and a
    # 20x20 px hole (like genuinely missing imagery).
    image = np.full((64, 64), BACKGROUND, dtype=np.uint8)
    image[:, 10] = NODATA
    image[30:50, 30:50] = NODATA

    filled, n_filled_px, n_missing_px = fill_small_gaps(image, SEAM_FILL_MAX_PX)

    # The line takes its neighbours' value; the hole's middle stays no-data
    # (only its outer ring, within the search distance, gets filled).
    assert np.all(filled[:, 10] == BACKGROUND)
    assert np.all(filled[35:45, 35:45] == NODATA)
    assert n_filled_px + n_missing_px == 64 + 20 * 20
    assert n_missing_px == np.count_nonzero(filled == NODATA)
    # The input array isn't modified.
    assert np.all(image[:, 10] == NODATA)


def test_fill_leaves_complete_tile_alone():
    image = np.full((8, 8), BACKGROUND, dtype=np.uint8)
    filled, n_filled_px, n_missing_px = fill_small_gaps(image, SEAM_FILL_MAX_PX)
    assert (n_filled_px, n_missing_px) == (0, 0)
    assert np.array_equal(filled, image)
