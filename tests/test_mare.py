"""Tests for the mare point lookup, using made-up polygons (no download needed)."""

import geopandas as gpd
import numpy as np
from shapely.geometry import box

from craters.data.mare import on_mare
from craters.geo.crs import moon_lonlat_crs


def test_points_inside_and_outside_mare():
    # Two overlapping squares: a point in both must still come back once, as True.
    mare = gpd.GeoDataFrame(
        geometry=[box(-10, -10, 10, 10), box(5, 5, 20, 20)], crs=moon_lonlat_crs()
    )
    lon_deg = np.array([0.0, 7.0, 15.0, 30.0, -50.0])
    lat_deg = np.array([0.0, 7.0, 15.0, 0.0, 40.0])
    np.testing.assert_array_equal(on_mare(mare, lon_deg, lat_deg), [True, True, True, False, False])
