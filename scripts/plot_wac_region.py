"""Figure: a WAC mosaic region with Robbins craters drawn on top.

Example (default: around Copernicus crater):
    uv run python scripts/plot_wac_region.py
    uv run python scripts/plot_wac_region.py --region -25 -15 5 15 --out docs/figures/my_region
"""

import argparse
import logging

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D

from craters.data.robbins import load_robbins
from craters.data.wac import open_wac, read_region
from craters.eval.plots import (
    COLORS,
    add_north_arrow,
    add_scale_bar,
    save_figure,
    set_style,
    style_map_axes,
)
from craters.geo.crs import circle_lonlat, map_to_lonlat
from craters.log import setup_logging

logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--region",
        nargs=4,
        type=float,
        default=[-25.0, -15.0, 5.0, 15.0],
        metavar=("LON_MIN", "LON_MAX", "LAT_MIN", "LAT_MAX"),
        help="degrees, east-positive longitude",
    )
    # Defaults are the Phase 1 size range from CLAUDE.md.
    parser.add_argument("--min-km", type=float, default=1.0)
    parser.add_argument("--max-km", type=float, default=20.0)
    parser.add_argument("--scale-km", type=float, default=50.0, help="scale bar length, km")
    parser.add_argument("--out", default="docs/figures/wac_robbins_copernicus")
    args = parser.parse_args()
    lon_min, lon_max, lat_min, lat_max = args.region

    setup_logging()
    set_style()

    craters = load_robbins()
    in_view = (
        craters["lon_deg"].between(lon_min, lon_max)
        & craters["lat_deg"].between(lat_min, lat_max)
        & craters["diameter_km"].between(args.min_km, args.max_km)
    )
    craters = craters[in_view]
    logger.info("%d Robbins craters %g-%g km in the region", len(craters), args.min_km, args.max_km)

    with open_wac() as src:
        image, transform = read_region(src, lon_min, lon_max, lat_min, lat_max)
        # Corners of the cut-out in lon/lat, so the image sits on lon/lat axes.
        height_px, width_px = image.shape
        lon_left, lat_top = map_to_lonlat(src.crs, *(transform @ (0, 0)))
        lon_right, lat_bottom = map_to_lonlat(src.crs, *(transform @ (width_px, height_px)))

    fig, ax = plt.subplots(figsize=(9, 9))
    # Stretch contrast between the 1st and 99th percentiles so a few very bright
    # crater walls don't leave the rest of the scene dark.
    vmin, vmax = np.percentile(image[image > 0], [1, 99])
    ax.imshow(
        image,
        cmap="gray",
        vmin=vmin,
        vmax=vmax,
        extent=(lon_left, lon_right, lat_bottom, lat_top),
        interpolation="lanczos",
    )

    # Each crater outline is a true circle on the sphere (see circle_lonlat).
    outlines = [
        np.column_stack(circle_lonlat(lon, lat, diameter / 2))
        for lon, lat, diameter in craters[["lon_deg", "lat_deg", "diameter_km"]].to_numpy()
    ]
    ax.add_collection(LineCollection(outlines, colors=COLORS["orange"], linewidths=0.5))

    ax.set_xlim(lon_min, lon_max)
    ax.set_ylim(lat_min, lat_max)
    style_map_axes(ax, lat_center_deg=(lat_min + lat_max) / 2)
    add_north_arrow(ax)
    add_scale_bar(ax, args.scale_km)
    ax.legend(
        handles=[
            Line2D(
                [],
                [],
                color=COLORS["orange"],
                label=f"Robbins (2018), {args.min_km:g}–{args.max_km:g} km (n = {len(craters):,})",
            )
        ],
        loc="upper left",
        framealpha=0.8,
    )
    ax.set_title("LROC WAC mosaic (100 m/px) with Robbins (2018) craters")

    # PNG only: the figure is mostly a raster image (see save_figure).
    save_figure(fig, args.out, formats=("png",))


if __name__ == "__main__":
    main()
