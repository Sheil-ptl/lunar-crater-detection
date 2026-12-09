"""Load the Robbins (2018) lunar crater database into the shared crater schema.

Robbins stores longitude as 0..360 degrees east. The project uses -180..180, and
this module is the only place that conversion happens.
"""

import logging
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from craters.data.download import dataset_path

logger = logging.getLogger(__name__)

# The CSV sits inside the downloaded zip; pandas reads it from there directly,
# so the 238 MB file never needs unpacking.
CSV_IN_ZIP = (
    "lunar_crater_database_robbins_2018_bundle/data/lunar_crater_database_robbins_2018.csv"
)

# Robbins fits both a circle and an ellipse to each rim. Our models output
# circles, so we compare against the circle fit.
RAW_COLUMNS = {
    "CRATER_ID": "crater_id",
    "LAT_CIRC_IMG": "lat_deg",
    "LON_CIRC_IMG": "lon_deg",
    "DIAM_CIRC_IMG": "diameter_km",  # already in km in the source file
}

SOURCE_NAME = "robbins2018"

# Column order used everywhere in the project, plus crater_id for tracing
# a match or miss back to the original Robbins record.
SCHEMA_COLUMNS = ["lat_deg", "lon_deg", "diameter_km", "score", "source"]


def wrap_lon_deg(lon_deg):
    """Convert longitudes in degrees to the range [-180, 180).

    Works on single numbers, NumPy arrays and pandas Series. Examples:
    270 -> -90, 360 -> 0, 180 -> -180.
    """
    return (np.asarray(lon_deg) + 180.0) % 360.0 - 180.0


def to_crater_schema(raw: pd.DataFrame) -> pd.DataFrame:
    """Turn a table with Robbins' original columns into the project's crater schema.

    Ground-truth craters have no model confidence, so score is 1.0 for all of them.
    """
    craters = raw[list(RAW_COLUMNS)].rename(columns=RAW_COLUMNS)
    craters["lon_deg"] = wrap_lon_deg(craters["lon_deg"])
    craters["score"] = 1.0
    craters["source"] = SOURCE_NAME
    return craters[[*SCHEMA_COLUMNS, "crater_id"]].reset_index(drop=True)


def load_robbins(zip_path: Path | None = None) -> pd.DataFrame:
    """Load all Robbins craters as lat_deg, lon_deg, diameter_km, score, source, crater_id.

    zip_path defaults to the downloaded file under CRATERS_DATA_DIR
    (run scripts/download_data.py --datasets robbins first).
    """
    zip_path = zip_path or dataset_path("robbins")
    with zipfile.ZipFile(zip_path) as archive, archive.open(CSV_IN_ZIP) as csv_file:
        raw = pd.read_csv(csv_file, usecols=list(RAW_COLUMNS))

    craters = to_crater_schema(raw)

    # Fail loudly rather than carry broken rows into labels and evaluation.
    n_missing = int(craters[["lat_deg", "lon_deg", "diameter_km"]].isna().any(axis=1).sum())
    if n_missing:
        raise ValueError(f"{n_missing} Robbins rows have missing lat/lon/diameter")

    logger.info("Loaded %d Robbins craters from %s", len(craters), zip_path)
    return craters
