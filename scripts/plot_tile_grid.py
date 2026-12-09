"""Figure: the tile grid over a WAC region, with one 2x2 block of neighbours highlighted.

Example (default: west of Copernicus):
    uv run python scripts/plot_tile_grid.py
    uv run python scripts/plot_tile_grid.py --region -25 -19 6 10 --out docs/figures/my_grid
"""

import argparse
import logging

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from craters.config import load_config
from craters.data.wac import open_wac, read_region
from craters.eval.plots import (
    COLORS,
    add_north_arrow,
    add_scale_bar,
    save_figure,
    set_style,
    style_map_axes,
)
from craters.geo.crs import map_to_lonlat
from craters.log import setup_logging
from craters.tiling.grid import tile_footprint_lonlat, tile_grid, tile_stride_m

logger = logging.getLogger(__name__)

# Colours for the four highlighted neighbours.
HIGHLIGHT_COLORS = [COLORS["orange"], COLORS["sky"], COLORS["green"], COLORS["purple"]]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--region",
        nargs=4,
        type=float,
        default=[-25.0, -19.0, 6.0, 10.0],
        metavar=("LON_MIN", "LON_MAX", "LAT_MIN", "LAT_MAX"),
        help="tiles whose centre is inside this box; degrees, east-positive longitude",
    )
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--scale-km", type=float, default=50.0, help="scale bar length, km")
    parser.add_argument("--out", default="docs/figures/tile_grid")
    args = parser.parse_args()
    lon_min, lon_max, lat_min, lat_max = args.region

    setup_logging()
    set_style()
    config = load_config(args.config)
    tile_size_px, pixel_size_m = config["tile_size_px"], config["pixel_size_m"]

    grid = tile_grid(
        lon_min, lon_max, lat_min, lat_max, tile_size_px, pixel_size_m, config["tile_overlap"]
    )
    footprints = {
        tile.tile_id: tile_footprint_lonlat(
            tile.lon_center_deg, tile.lat_center_deg, tile_size_px, pixel_size_m
        )
        for tile in grid.itertuples()
    }

    # Show the imagery out to the outermost tile edges, so edge tiles are drawn whole.
    all_lon = np.concatenate([lon for lon, _ in footprints.values()])
    all_lat = np.concatenate([lat for _, lat in footprints.values()])
    view = (all_lon.min(), all_lon.max(), all_lat.min(), all_lat.max())
    with open_wac() as src:
        image, transform = read_region(src, *view)
        height_px, width_px = image.shape
        lon_left, lat_top = map_to_lonlat(src.crs, *(transform @ (0, 0)))
        lon_right, lat_bottom = map_to_lonlat(src.crs, *(transform @ (width_px, height_px)))

    fig, ax = plt.subplots(figsize=(11, 8))
    vmin, vmax = np.percentile(image[image > 0], [1, 99])
    ax.imshow(
        image,
        cmap="gray",
        vmin=vmin,
        vmax=vmax,
        extent=(lon_left, lon_right, lat_bottom, lat_top),
        interpolation="lanczos",
    )

    # Every tile, faint, so the overlap pattern is visible.
    for lon_deg, lat_deg in footprints.values():
        ax.plot(lon_deg, lat_deg, color="white", alpha=0.6, linewidth=0.9)
    ax.plot(grid["lon_center_deg"], grid["lat_center_deg"], "+", color="white", alpha=0.6, ms=5)

    # One 2x2 block near the middle: two neighbours in a row and the two below
    # them. Each pair overlaps by half a tile in both directions.
    mid_row = sorted(grid["row"].unique())[len(grid["row"].unique()) // 2]
    upper = grid[grid["row"] == mid_row]
    upper = upper.iloc[len(upper) // 2 - 1 : len(upper) // 2 + 1]
    lower = grid[grid["row"] == mid_row - 1]
    # In the row below, the two tiles nearest in longitude to those above.
    lower = lower.iloc[
        [np.abs(lower["lon_center_deg"] - lon).argmin() for lon in upper["lon_center_deg"]]
    ]
    for color, tile in zip(
        HIGHLIGHT_COLORS, [*upper.itertuples(), *lower.itertuples()], strict=True
    ):
        lon_deg, lat_deg = footprints[tile.tile_id]
        ax.plot(lon_deg, lat_deg, color=color, linewidth=2.2)
        ax.plot(tile.lon_center_deg, tile.lat_center_deg, "o", color=color, ms=6)
        ax.annotate(
            tile.tile_id,
            (tile.lon_center_deg, tile.lat_center_deg),
            xytext=(5, 5),
            textcoords="offset points",
            color=color,
            fontsize=9,
            fontweight="bold",
        )

    # Dashed box: the region asked for. Tiles belong to it by their centre.
    ax.plot(
        [lon_min, lon_max, lon_max, lon_min, lon_min],
        [lat_min, lat_min, lat_max, lat_max, lat_min],
        color=COLORS["yellow"],
        linestyle="--",
        linewidth=1.5,
    )

    ax.set_xlim(view[0], view[1])
    ax.set_ylim(view[2], view[3])
    style_map_axes(ax, lat_center_deg=(lat_min + lat_max) / 2)
    add_north_arrow(ax)
    add_scale_bar(ax, args.scale_km)

    stride_km = tile_stride_m(tile_size_px, pixel_size_m, config["tile_overlap"]) / 1000
    tile_km = tile_size_px * pixel_size_m / 1000
    ax.legend(
        handles=[
            Line2D([], [], color="white", alpha=0.6, label=f"Tile outline ({len(grid)} tiles)"),
            Line2D([], [], color=COLORS["orange"], lw=2.2, label="2x2 block of neighbours"),
            Line2D(
                [],
                [],
                color=COLORS["yellow"],
                ls="--",
                label="Region (tiles whose centre is inside)",
            ),
        ],
        loc="upper left",
        framealpha=0.85,
    )
    ax.set_title(
        f"Tile grid: {tile_size_px} px ({tile_km:g} km) tiles, centres every "
        f"{stride_km:g} km (50% overlap)"
    )

    # PNG only: the figure is mostly raster imagery (see save_figure).
    save_figure(fig, args.out, formats=("png",))


if __name__ == "__main__":
    main()
