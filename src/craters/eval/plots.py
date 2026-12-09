"""Shared figure style and saving, so every figure in the project looks consistent."""

import logging
from pathlib import Path

import matplotlib

# Non-interactive backend: figures are written to files, which also works on
# machines with no display (Kaggle, remote desktops).
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  (must come after choosing the backend)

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


def save_figure(fig: plt.Figure, path_stem: str | Path) -> list[Path]:
    """Save a figure as both PNG (for the README) and SVG (sharp at any size).

    path_stem is the path without an extension, e.g. docs/figures/robbins_sizes.
    """
    path_stem = Path(path_stem)
    path_stem.parent.mkdir(parents=True, exist_ok=True)
    paths = [path_stem.with_suffix(".png"), path_stem.with_suffix(".svg")]
    for path in paths:
        fig.savefig(path)
    logger.info("Saved figure %s (.png, .svg)", path_stem)
    return paths
