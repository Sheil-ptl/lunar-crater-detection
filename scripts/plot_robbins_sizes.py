"""Figure: how many Robbins craters there are at each diameter, with the Phase 1 range shaded.

Example:
    uv run python scripts/plot_robbins_sizes.py
"""

import argparse
import logging

import matplotlib.pyplot as plt
import numpy as np

from craters.data.robbins import load_robbins
from craters.eval.plots import COLORS, save_figure, set_style
from craters.log import setup_logging

logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    # Defaults are the Phase 1 size range from CLAUDE.md (10-200 px at 100 m/px).
    parser.add_argument("--min-km", type=float, default=1.0, help="shaded range start, km")
    parser.add_argument("--max-km", type=float, default=20.0, help="shaded range end, km")
    parser.add_argument("--out", default="docs/figures/robbins_size_distribution")
    args = parser.parse_args()

    setup_logging()
    set_style()
    craters = load_robbins()
    diameter_km = craters["diameter_km"].to_numpy()

    # Crater sizes span three orders of magnitude, so bins are evenly spaced in
    # log(diameter): 10 bins per factor of 10. On linear bins everything
    # above a few km would be squashed into the first bar.
    bins_per_decade = 10
    decades = np.log10(diameter_km.max()) - np.log10(diameter_km.min())
    edges_km = np.logspace(
        np.log10(diameter_km.min()),
        np.log10(diameter_km.max()),
        int(np.ceil(decades * bins_per_decade)) + 1,
    )
    # logspace can round the last edge to just below the largest diameter, which
    # would silently drop that crater. Pin both ends exactly, then check nothing was lost.
    edges_km[0], edges_km[-1] = diameter_km.min(), diameter_km.max()
    counts, _ = np.histogram(diameter_km, bins=edges_km)
    if counts.sum() != len(diameter_km):
        raise RuntimeError(f"Histogram holds {counts.sum()} craters, expected {len(diameter_km)}")

    in_range = (diameter_km >= args.min_km) & (diameter_km <= args.max_km)
    logger.info(
        "%d of %d craters (%.1f%%) are %.0f-%.0f km",
        in_range.sum(),
        len(diameter_km),
        100 * in_range.mean(),
        args.min_km,
        args.max_km,
    )

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.axvspan(
        args.min_km,
        args.max_km,
        color=COLORS["orange"],
        alpha=0.2,
        label=f"Phase 1 range ({args.min_km:g}–{args.max_km:g} km): {in_range.sum():,} craters",
    )
    ax.stairs(counts, edges_km, color=COLORS["blue"], linewidth=1.5, label="Robbins (2018)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    # Start just below 1 so bins holding a single crater (the largest basins) stay visible.
    ax.set_ylim(bottom=0.7)
    ax.set_xlabel("Crater diameter (km)")
    ax.set_ylabel("Number of craters per bin\n(10 log-spaced bins per decade)")
    ax.set_title(f"Robbins (2018) lunar craters by size, n = {len(diameter_km):,}")
    # The curve runs from top-left to bottom-right, so the lower-left corner is empty.
    ax.legend(loc="lower left", frameon=False)

    save_figure(fig, args.out)


if __name__ == "__main__":
    main()
