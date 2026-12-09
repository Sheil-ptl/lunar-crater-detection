"""Load the LROC mare boundary map (Nelson et al. 2014) as polygons in lon/lat.

Mare (the dark, smooth basalt plains) and highlands look very different and
have very different crater densities, so results are reported for each, and
every split must contain both.
"""

import logging
from pathlib import Path

import geopandas as gpd
import numpy as np

from craters.data.download import dataset_path
from craters.geo.crs import moon_lonlat_crs, moon_radius_m

logger = logging.getLogger(__name__)

_SHAPEFILE_IN_ZIP = "LROC_GLOBAL_MARE_180.SHP"


def load_mare(zip_path: Path | None = None) -> gpd.GeoDataFrame:
    """Mare polygons, read straight from the downloaded zip.

    Columns: mare_name, area_km2, geometry (lon -180..180, lat in degrees).
    zip_path defaults to the file under CRATERS_DATA_DIR
    (run scripts/download_data.py --datasets mare first).
    """
    zip_path = Path(zip_path or dataset_path("mare"))
    mare = gpd.read_file(f"zip://{zip_path.as_posix()}!{_SHAPEFILE_IN_ZIP}")

    # Same check as the WAC: the polygons must sit on the IAU 2015 sphere, or
    # "is this tile on mare?" would be answered for the wrong place.
    radius_m = mare.crs.ellipsoid.semi_major_metre
    if not np.isclose(radius_m, moon_radius_m()):
        raise ValueError(f"Mare map radius {radius_m} m != IAU 2015 Moon {moon_radius_m()} m")
    # The file's own CRS is an unnamed sphere with that radius; label it with the
    # project's Moon CRS so it combines with everything else without warnings.
    mare = mare.set_crs(moon_lonlat_crs(), allow_override=True)

    # A few hand-digitised outlines cross or touch themselves. Point-in-polygon
    # tests on those can give wrong answers, so repair them (and say how many).
    n_invalid = int((~mare.is_valid).sum())
    if n_invalid:
        logger.info("Repairing %d invalid mare polygons with make_valid", n_invalid)
        mare["geometry"] = mare.make_valid()

    # Column names as in the file (its README writes them in capitals: AREA_KM).
    mare = mare.rename(columns={"MARE_NAME": "mare_name", "Area_km": "area_km2"})
    logger.info("Loaded %d mare polygons from %s", len(mare), zip_path)
    return mare[["mare_name", "area_km2", "geometry"]]


def on_mare(mare: gpd.GeoDataFrame, lon_deg, lat_deg) -> np.ndarray:
    """True where a point (lon, lat in degrees) lies inside a mare polygon.

    Flat lon/lat geometry is fine here: the polygons were digitised in lon/lat
    with dense vertices, so their edges follow the map the same way.
    """
    points = gpd.GeoDataFrame(
        geometry=gpd.points_from_xy(np.asarray(lon_deg), np.asarray(lat_deg)),
        crs=mare.crs,
    )
    hits = gpd.sjoin(points, mare[["geometry"]], how="left", predicate="within")
    # A point in two overlapping polygons appears twice; collapse back per point.
    return hits["index_right"].notna().groupby(level=0).any().to_numpy()
