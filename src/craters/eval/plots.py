"""Shared figure style and saving, so every figure in the project looks consistent."""

import logging
from pathlib import Path

import matplotlib

# Non-interactive backend: figures are written to files, which also works on
# machines with no display (Kaggle, remote desktops).
matplotlib.use("Agg")
import matplotlib.patheffects as path_effects  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402  (must come after choosing the backend)
import numpy as np  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

from craters.geo.crs import walk_east_lonlat  # noqa: E402

logger = logging.getLogger(__name__)

# Okabe-Ito palette: distinguishable with the common forms of colour blindness.
COLORS = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "green": "#009E73",
    "vermillion": "#D55E00",
    "sky": "#56B4E9",
    "purple": "#CC79A7",
    "yellow": "#F0E442",
    "black": "#000000",
    "gray": "#999999",
}


def set_style() -> None:
    """Apply the project's figure style. Call before creating figures."""
    plt.rcParams.update(
        {
            "figure.dpi": 100,
            "savefig.dpi": 200,
            "savefig.bbox": "tight",
            "font.size": 11,
            "axes.titlesize": 12,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.3,
            "axes.prop_cycle": matplotlib.cycler(color=list(COLORS.values())),
        }
    )


def save_figure(
    fig: plt.Figure, path_stem: str | Path, formats: tuple[str, ...] = ("png", "svg")
) -> list[Path]:
    """Save a figure as PNG (for the README) and SVG (sharp at any size).

    path_stem is the path without an extension, e.g. docs/figures/robbins_sizes.
    Map figures with imagery pass formats=("png",): an SVG would just embed the
    same raster image, adding megabytes without making anything sharper.
    """
    path_stem = Path(path_stem)
    path_stem.parent.mkdir(parents=True, exist_ok=True)
    paths = [path_stem.with_suffix(f".{fmt}") for fmt in formats]
    for path in paths:
        fig.savefig(path)
    logger.info("Saved figure %s (%s)", path_stem, ", ".join(f".{fmt}" for fmt in formats))
    return paths


# --- Map figures -------------------------------------------------------------
# Map figures are drawn on lon/lat axes (degrees). Geospatial reviewers expect
# gridlines, a north arrow and a scale bar, so every map gets all three.

# A thin dark outline keeps white text and lines readable on bright terrain.
_OUTLINE = [path_effects.withStroke(linewidth=3, foreground="black")]


def _format_lon(lon_deg: float, _pos=None) -> str:
    if np.isclose(lon_deg, 0):
        return "0°"
    return f"{abs(lon_deg):g}°{'E' if lon_deg > 0 else 'W'}"


def _format_lat(lat_deg: float, _pos=None) -> str:
    if np.isclose(lat_deg, 0):
        return "0°"
    return f"{abs(lat_deg):g}°{'N' if lat_deg > 0 else 'S'}"


def style_map_axes(ax: plt.Axes, lat_center_deg: float) -> None:
    """Label lon/lat axes as 20°W / 10°N, show gridlines, and set a true-shape aspect.

    On an equirectangular map, one degree of longitude covers cos(lat) times
    less ground than one degree of latitude. Stretching the y-axis by
    1/cos(lat) makes round craters look round near the map's centre latitude.
    """
    ax.set_aspect(1.0 / np.cos(np.radians(lat_center_deg)))
    ax.xaxis.set_major_formatter(FuncFormatter(_format_lon))
    ax.yaxis.set_major_formatter(FuncFormatter(_format_lat))
    ax.grid(True, color="white", alpha=0.35, linewidth=0.6)
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")


def add_north_arrow(ax: plt.Axes, x_frac: float = 0.93, y_frac: float = 0.86) -> None:
    """Draw a north arrow in the top-right corner. North is straight up on these maps."""
    ax.annotate(
        "N",
        xy=(x_frac, y_frac + 0.08),
        xytext=(x_frac, y_frac),
        xycoords="axes fraction",
        ha="center",
        va="top",
        fontsize=12,
        fontweight="bold",
        color="white",
        path_effects=_OUTLINE,
        arrowprops={"arrowstyle": "-|>", "color": "white", "linewidth": 2},
    )


def add_scale_bar(
    ax: plt.Axes, length_km: float, x_frac: float = 0.05, y_frac: float = 0.05
) -> None:
    """Draw a scale bar of length_km in the bottom-left corner.

    The bar's end point is found by walking length_km due east on the Moon's
    sphere, so it's the true ground distance at the bar's latitude.
    """
    lon_min, lon_max = ax.get_xlim()
    lat_min, lat_max = ax.get_ylim()
    lon_start = lon_min + x_frac * (lon_max - lon_min)
    lat_bar = lat_min + y_frac * (lat_max - lat_min)
    lon_end = walk_east_lonlat(lon_start, lat_bar, length_km)

    ax.plot(
        [lon_start, lon_end],
        [lat_bar, lat_bar],
        color="white",
        linewidth=3,
        solid_capstyle="butt",
        path_effects=_OUTLINE,
    )
    ax.text(
        (lon_start + lon_end) / 2,
        lat_bar + 0.015 * (lat_max - lat_min),
        f"{length_km:g} km",
        ha="center",
        va="bottom",
        color="white",
        fontsize=10,
        path_effects=_OUTLINE,
    )
