"""Moon coordinate reference systems and point conversions.

All conversions go through pyproj and rasterio. The Moon's radius is never typed
by hand: it comes from the IAU 2015 definition that pyproj ships with.
"""

from functools import cache, lru_cache

import numpy as np
from affine import Affine
from pyproj import CRS, Geod, Transformer

# IAU 2015 Moon, spherical, planetocentric lat/lon in degrees (R = 1737.4 km).
MOON_LONLAT_CRS_CODE = "IAU_2015:30100"


@cache
def moon_lonlat_crs() -> CRS:
    """The project's lat/lon CRS for the Moon (planetocentric degrees, sphere)."""
    return CRS(MOON_LONLAT_CRS_CODE)


@cache
def moon_geod() -> Geod:
    """Distance/direction calculator on the Moon's sphere, for km-based geometry."""
    return moon_lonlat_crs().get_geod()


def moon_radius_m() -> float:
    """Moon radius in metres, read from the IAU 2015 CRS definition."""
    return moon_lonlat_crs().ellipsoid.semi_major_metre


# Bounded: every tile has its own CRS, so an unbounded cache would keep one
# Transformer per tile (~50k for the full set). Recent ones are what get reused.
@lru_cache(maxsize=1024)
def _transformer(src: CRS, dst: CRS) -> Transformer:
    # always_xy=True means (lon, lat) / (x, y) order everywhere, regardless of
    # what axis order the CRS definition declares. Cached because building a
    # Transformer is slow and the same pair is used over and over.
    return Transformer.from_crs(src, dst, always_xy=True)


def lonlat_to_map(map_crs: CRS, lon_deg, lat_deg):
    """Convert Moon lon/lat (degrees) to map x/y (metres) in map_crs."""
    return _transformer(moon_lonlat_crs(), CRS(map_crs)).transform(lon_deg, lat_deg)


def map_to_lonlat(map_crs: CRS, x_m, y_m):
    """Convert map x/y (metres) in map_crs back to Moon lon/lat (degrees)."""
    return _transformer(CRS(map_crs), moon_lonlat_crs()).transform(x_m, y_m)


def lonlat_to_pixel(map_crs: CRS, transform: Affine, lon_deg, lat_deg):
    """Convert lon/lat (degrees) to fractional pixel (x_px, y_px) = (column, row).

    Pixel (0, 0) is the top-left corner of the top-left pixel, so the centre of
    that pixel is (0.5, 0.5). `transform` maps pixel -> map; its inverse maps back.
    """
    x_m, y_m = lonlat_to_map(map_crs, lon_deg, lat_deg)
    return ~transform @ (np.asarray(x_m), np.asarray(y_m))


def pixel_to_lonlat(map_crs: CRS, transform: Affine, x_px, y_px):
    """Convert fractional pixel (column, row) to lon/lat (degrees)."""
    x_m, y_m = transform @ (np.asarray(x_px), np.asarray(y_px))
    return map_to_lonlat(map_crs, x_m, y_m)


def circle_lonlat(lon_deg: float, lat_deg: float, radius_km: float, n_points: int = 64):
    """Outline of a circle of radius_km on the Moon's surface, as lon/lat arrays (degrees).

    Points are found by walking radius_km from the centre in n_points directions,
    so the outline is a true circle on the sphere: it appears stretched
    east-west on an equirectangular map, exactly as a real crater does.
    """
    azimuth_deg = np.linspace(0.0, 360.0, n_points)
    lon_out, lat_out, _ = moon_geod().fwd(
        np.full(n_points, lon_deg),
        np.full(n_points, lat_deg),
        azimuth_deg,
        np.full(n_points, radius_km * 1000.0),
    )
    return np.asarray(lon_out), np.asarray(lat_out)


def walk_east_lonlat(lon_deg: float, lat_deg: float, dist_km: float) -> float:
    """Longitude (degrees) reached by walking dist_km due east from (lon, lat), for scale bars."""
    lon_out, _, _ = moon_geod().fwd(lon_deg, lat_deg, 90.0, dist_km * 1000.0)
    return float(lon_out)
