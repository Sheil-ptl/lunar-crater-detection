"""Tests for converting Robbins' columns to the project's crater schema.

These use a tiny hand-made table, so they run without downloading the real database.
"""

import numpy as np
import pandas as pd
import pytest

from craters.data.robbins import SCHEMA_COLUMNS, to_crater_schema, wrap_lon_deg


@pytest.mark.parametrize(
    ("lon_robbins_deg", "lon_expected_deg"),
    [
        (0.0, 0.0),
        (90.0, 90.0),
        (179.9, 179.9),
        (180.0, -180.0),  # 180 E and 180 W are the same meridian; we keep -180
        (270.0, -90.0),  # 270 E is 90 W
        (359.5, -0.5),  # just west of the prime meridian
        (360.0, 0.0),  # Robbins has a few craters at exactly 360
    ],
)
def test_wrap_lon_deg(lon_robbins_deg, lon_expected_deg):
    assert wrap_lon_deg(lon_robbins_deg) == pytest.approx(lon_expected_deg)


def test_wrap_lon_deg_output_range():
    lon_deg = np.linspace(0, 360, 1001)
    wrapped_deg = wrap_lon_deg(lon_deg)
    assert wrapped_deg.min() >= -180
    assert wrapped_deg.max() < 180


def _robbins_like_table() -> pd.DataFrame:
    # Two rows with Robbins' real column names, plus a column we should drop.
    return pd.DataFrame(
        {
            "CRATER_ID": ["00-1-000000", "00-1-000001"],
            "LAT_CIRC_IMG": [-19.8304, 44.7763],
            "LON_CIRC_IMG": [264.757, 12.5],
            "DIAM_CIRC_IMG": [940.96, 3.2],
            "DIAM_ELLI_MAJOR_IMG": [975.874, 3.4],
        }
    )


def test_to_crater_schema_columns():
    craters = to_crater_schema(_robbins_like_table())
    assert list(craters.columns) == [*SCHEMA_COLUMNS, "crater_id"]


def test_to_crater_schema_values():
    craters = to_crater_schema(_robbins_like_table())

    # Latitude and diameter pass through unchanged; longitude is wrapped.
    assert craters["lat_deg"].tolist() == [-19.8304, 44.7763]
    assert craters["diameter_km"].tolist() == [940.96, 3.2]
    assert craters["lon_deg"].tolist() == pytest.approx([264.757 - 360, 12.5])
    assert (craters["score"] == 1.0).all()
    assert (craters["source"] == "robbins2018").all()
    assert craters["crater_id"].tolist() == ["00-1-000000", "00-1-000001"]
