"""Local map projection for one tile, so craters are round and every pixel is the same size.

The WAC mosaic is equirectangular: one pixel always covers 100 m north-south, but
only 100·cos(lat) m east-west of real ground. Craters are therefore stretched
east-west by 1/cos(lat) (1.4x at 45°, 2x at 60°). A model trained on that would
see the same crater differently at every latitude.

So every tile gets its own flat map, a stereographic projection whose centre
point is the tile's centre:

- Stereographic maps every circle on the sphere to an exact circle on the map,
  so craters are round, not just close to round.
- Its scale grows slowly away from the centre (by 1 + (dist / 2R)^2). At the
  corner of a 51.2 km tile that's +0.011%, about 0.01 px on a 100 px crater.

Pixel <-> lon/lat conversion for a tile uses the same functions as the mosaic
(`lonlat_to_pixel` / `pixel_to_lonlat` in geo/crs.py), given the tile's CRS
and transform, so there is a single conversion path for every grid.
"""

import logging
from functools import lru_cache

import numpy as np
import rasterio
import rasterio.crs
from affine import Affine
from pyproj import CRS
from pyproj.crs import ProjectedCRS
from pyproj.crs.coordinate_operation import StereographicConversion
from rasterio.enums import Resampling
from rasterio.fill import fillnodata
from rasterio.warp import reproject

from craters.geo.crs import lonlat_to_pixel, moon_geod, moon_lonlat_crs, pixel_to_lonlat

logger = logging.getLogger(__name__)

# Pixel value meaning "no imagery here", the same as in the WAC mosaic.
NODATA = 0

# Largest gap (px) that fill_small_gaps fills from its neighbours. The WAC
# mosaic is ~6 m short of the full circumference, which leaves a sliver under
# one tile pixel wide at lon ±180°. 2 px covers that with margin, while real
# holes (missing imagery, tens of pixels) stay no-data and get logged. It's a
# fixed property of the mosaic, not a tuning knob, so it lives here, not in config.
SEAM_FILL_MAX_PX = 2


# Bounded for the same reason as geo/crs.py's transformer cache: one entry per tile.
@lru_cache(maxsize=1024)
def local_crs(lon_center_deg: float, lat_center_deg: float) -> CRS:
    """Stereographic CRS on the Moon's sphere, centred on (lon, lat) in degrees.

    The centre point maps to (0, 0) m and north is straight up there. The sphere
    comes from the IAU 2015 Moon CRS, so no radius or proj string is typed here.
    """
    conversion = StereographicConversion(
        latitude_natural_origin=lat_center_deg,
        longitude_natural_origin=lon_center_deg,
    )
    return ProjectedCRS(
        conversion=conversion,
        geodetic_crs=moon_lonlat_crs(),
        name=f"Moon stereographic at lon {lon_center_deg:g}, lat {lat_center_deg:g}",
    )


def tile_transform(tile_size_px: int, pixel_size_m: float) -> Affine:
    """Pixel -> map-metre transform for a square tile centred on the map origin.

    The tile's centre point (map (0, 0) m) sits at pixel (tile_size_px / 2,
    tile_size_px / 2): for a 512 px tile that's (256, 256), the corner shared
    by the four middle pixels. Rows grow downward (south), hence the -pixel_size_m.
    """
    half_width_m = tile_size_px * pixel_size_m / 2
    return Affine(pixel_size_m, 0.0, -half_width_m, 0.0, -pixel_size_m, half_width_m)


def _resampling_scale(
    src: rasterio.DatasetReader, lon_deg: float, lat_deg: float, pixel_size_m: float
) -> tuple[float, float]:
    """Tile pixels per mosaic pixel (east-west, north-south) at a point.

    Measured as the ground size of one mosaic pixel there divided by the tile's
    pixel size. For the WAC at 100 m/px into 100 m tiles that's (cos(lat), 1):
    mosaic pixels get narrower toward the poles, so several fit in one tile pixel.
    """
    x_px, y_px = lonlat_to_pixel(src.crs, src.transform, lon_deg, lat_deg)
    # The point, one mosaic pixel east of it and one south of it.
    lon_3, lat_3 = pixel_to_lonlat(
        src.crs, src.transform, np.array([x_px, x_px + 1, x_px]), np.array([y_px, y_px, y_px + 1])
    )
    _, _, step_m = moon_geod().inv(lon_3[[0, 0]], lat_3[[0, 0]], lon_3[[1, 2]], lat_3[[1, 2]])
    return float(step_m[0] / pixel_size_m), float(step_m[1] / pixel_size_m)


def fill_small_gaps(image: np.ndarray, max_fill_px: float) -> tuple[np.ndarray, int, int]:
    """Fill no-data pixels within max_fill_px of valid imagery from their neighbours.

    Returns (filled_image, n_filled_px, n_still_missing_px). Pixels further than
    max_fill_px from any valid pixel are left as NODATA, so large holes stay visible.
    """
    missing = image == NODATA
    n_missing_px = int(np.count_nonzero(missing))
    if n_missing_px == 0 or n_missing_px == image.size:
        return image, 0, n_missing_px
    # fillnodata (GDAL) interpolates each gap pixel from valid pixels within the
    # search distance, weighted by inverse distance. mask: nonzero = valid.
    filled = fillnodata(image.copy(), mask=~missing, max_search_distance=max_fill_px)
    n_still_missing_px = int(np.count_nonzero(filled == NODATA))
    return filled, n_missing_px - n_still_missing_px, n_still_missing_px


def reproject_tile(
    src: rasterio.DatasetReader,
    lon_center_deg: float,
    lat_center_deg: float,
    tile_size_px: int,
    pixel_size_m: float,
    resampling: str,
) -> tuple[np.ndarray, CRS, Affine]:
    """Cut one square tile out of a mosaic, reprojected to its local stereographic map.

    src is an open mosaic (e.g. from `open_wac()`), with no-data value 0.
    resampling names a rasterio method, e.g. "bilinear".

    Returns (image, crs, transform): image is a (tile_size_px, tile_size_px)
    array of the mosaic's dtype, and crs + transform georeference it, so
    `lonlat_to_pixel(crs, transform, ...)` finds any point in the tile.
    """
    crs = local_crs(lon_center_deg, lat_center_deg)
    transform = tile_transform(tile_size_px, pixel_size_m)
    image = np.full((tile_size_px, tile_size_px), NODATA, dtype=src.dtypes[0])

    # GDAL does the resampling: for each tile pixel it finds the matching mosaic
    # position and interpolates, reading only the mosaic rows it needs.
    #
    # XSCALE/YSCALE tell GDAL how many tile pixels there are per mosaic pixel.
    # GDAL otherwise guesses this from the width of the mosaic window it reads.
    # For a tile crossing lon ±180° that window is the full mosaic width (the
    # tile touches both edges), so it guesses ~1/40 and blurs the tile into a
    # smear. Giving the true ratio keeps those tiles as sharp as any other.
    x_scale, y_scale = _resampling_scale(src, lon_center_deg, lat_center_deg, pixel_size_m)
    reproject(
        source=rasterio.band(src, 1),
        destination=image,
        src_nodata=NODATA,
        dst_transform=transform,
        dst_crs=rasterio.crs.CRS.from_wkt(crs.to_wkt()),
        dst_nodata=NODATA,
        resampling=Resampling[resampling],
        XSCALE=x_scale,
        YSCALE=y_scale,
    )

    # Missing pixels would look like black shadows to a model, e.g. a black line
    # down tiles at lon ±180° (the mosaic's seam sliver). Thin gaps like that are
    # filled from their neighbours; anything bigger is real missing imagery,
    # which the global mosaic shouldn't have within ±60°, so say so loudly.
    image, n_filled_px, n_missing_px = fill_small_gaps(image, SEAM_FILL_MAX_PX)
    if n_filled_px:
        logger.debug(
            "Tile at lon %.3f, lat %.3f: filled %d thin-gap pixels",
            lon_center_deg,
            lat_center_deg,
            n_filled_px,
        )
    if n_missing_px:
        logger.warning(
            "Tile at lon %.3f, lat %.3f has %d no-data pixels (%.1f%%)",
            lon_center_deg,
            lat_center_deg,
            n_missing_px,
            100 * n_missing_px / image.size,
        )
    return image, crs, transform
