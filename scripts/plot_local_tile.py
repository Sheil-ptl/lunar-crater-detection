"""Figure: one tile as stored in the WAC mosaic vs reprojected to its local map.

Left: the mosaic's own pixels (equirectangular), where craters are stretched
east-west by 1/cos(lat). Right: the same ground reprojected to a stereographic
map centred on the tile, where they're round. Robbins craters drawn on both.

Example (default: a far-side highlands tile at 55.5°N):
    uv run python scripts/plot_local_tile.py
    uv run python scripts/plot_local_tile.py --center -20 10 --out docs/figures/my_tile
"""

import argparse
import logging

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D

from craters.config import load_config
from craters.data.robbins import load_robbins
from craters.data.wac import open_wac, read_region
from craters.eval.plots import (
    COLORS,
    add_graticule_px,
    add_north_arrow,
    add_scale_bar_px,
    save_figure,
    set_style,
)
from craters.geo.crs import circle_lonlat, lonlat_to_pixel, pixel_to_lonlat, walk_east_lonlat
from craters.geo.local import reproject_tile
from craters.log import setup_logging

logger = logging.getLogger(__name__)

SCALE_BAR_KM = 10.0
GRID_STEP_DEG = 0.5


def _draw_panel(ax, image, lonlat_to_px, craters, vmin, vmax, title, scale_bar_px):
    """Image + Robbins outlines + gridlines, north arrow and scale bar, all in pixel coordinates."""
    height_px, width_px = image.shape
    # extent puts pixel (0, 0)'s top-left corner at (0, 0), matching the project's
    # pixel convention, so outlines from lonlat_to_px line up with the image.
    ax.imshow(image, cmap="gray", vmin=vmin, vmax=vmax, extent=(0, width_px, height_px, 0))

    outlines = []
    for lon_deg, lat_deg, diameter_km in craters[["lon_deg", "lat_deg", "diameter_km"]].to_numpy():
        x_px, y_px = lonlat_to_px(*circle_lonlat(lon_deg, lat_deg, diameter_km / 2))
        outlines.append(np.column_stack([x_px, y_px]))
    ax.add_collection(LineCollection(outlines, colors=COLORS["orange"], linewidths=0.8))

    # Corner lon/lats give the range the gridlines need to cover.
    corner_lon_deg, corner_lat_deg = lonlat_to_px.inverse(
        np.array([0, width_px, 0, width_px]), np.array([0, 0, height_px, height_px])
    )
    lon_lines = np.arange(
        np.floor(corner_lon_deg.min() / GRID_STEP_DEG) * GRID_STEP_DEG,
        corner_lon_deg.max() + GRID_STEP_DEG,
        GRID_STEP_DEG,
    )
    lat_lines = np.arange(
        np.floor(corner_lat_deg.min() / GRID_STEP_DEG) * GRID_STEP_DEG,
        corner_lat_deg.max() + GRID_STEP_DEG,
        GRID_STEP_DEG,
    )
    add_graticule_px(ax, lonlat_to_px, lon_lines, lat_lines, width_px, height_px)
    add_north_arrow(ax)
    add_scale_bar_px(ax, scale_bar_px, f"{SCALE_BAR_KM:g} km")
    ax.set_title(title)


class _PixelConverter:
    """lon/lat <-> pixel for one image grid, callable as f(lon, lat) -> (x, y)."""

    def __init__(self, crs, transform):
        self.crs, self.transform = crs, transform

    def __call__(self, lon_deg, lat_deg):
        return lonlat_to_pixel(self.crs, self.transform, lon_deg, lat_deg)

    def inverse(self, x_px, y_px):
        return pixel_to_lonlat(self.crs, self.transform, x_px, y_px)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--center",
        nargs=2,
        type=float,
        default=[154.0, 55.5],
        metavar=("LON", "LAT"),
        help="tile centre, degrees, east-positive longitude",
    )
    parser.add_argument("--config", default="configs/base.yaml")
    # Defaults are the Phase 1 size range from CLAUDE.md.
    parser.add_argument("--min-km", type=float, default=1.0)
    parser.add_argument("--max-km", type=float, default=20.0)
    parser.add_argument("--out", default="docs/figures/local_reprojection")
    args = parser.parse_args()
    lon_center_deg, lat_center_deg = args.center

    setup_logging()
    set_style()
    config = load_config(args.config)

    with open_wac() as src:
        tile, tile_crs, tile_transform = reproject_tile(
            src,
            lon_center_deg,
            lat_center_deg,
            config["tile_size_px"],
            config["pixel_size_m"],
            config["resampling"],
        )
        tile_px = _PixelConverter(tile_crs, tile_transform)

        # The same ground in the mosaic: the lon/lat box around the tile's outline.
        edge_px = np.linspace(0, config["tile_size_px"], 100)
        border_x_px = np.concatenate([edge_px, edge_px, np.zeros(100), np.full(100, edge_px[-1])])
        border_y_px = np.concatenate([np.zeros(100), np.full(100, edge_px[-1]), edge_px, edge_px])
        border_lon_deg, border_lat_deg = tile_px.inverse(border_x_px, border_y_px)
        lon_min, lon_max = border_lon_deg.min(), border_lon_deg.max()
        lat_min, lat_max = border_lat_deg.min(), border_lat_deg.max()
        mosaic, mosaic_transform = read_region(src, lon_min, lon_max, lat_min, lat_max)
        mosaic_px = _PixelConverter(src.crs, mosaic_transform)

    craters = load_robbins()
    craters = craters[
        craters["lon_deg"].between(lon_min, lon_max)
        & craters["lat_deg"].between(lat_min, lat_max)
        & craters["diameter_km"].between(args.min_km, args.max_km)
    ]
    logger.info(
        "%d Robbins craters %g-%g km around the tile", len(craters), args.min_km, args.max_km
    )

    # One contrast stretch for both panels (1st-99th percentile of the tile), so
    # brightness differences come from the data, not the display.
    vmin, vmax = np.percentile(tile[tile > 0], [1, 99])

    # Scale bars: 10 km measured on the ground, converted to each image's pixels.
    lon_east_deg = walk_east_lonlat(lon_center_deg, lat_center_deg, SCALE_BAR_KM)
    mosaic_x_px, _ = mosaic_px(np.array([lon_center_deg, lon_east_deg]), np.full(2, lat_center_deg))
    tile_x_px, _ = tile_px(np.array([lon_center_deg, lon_east_deg]), np.full(2, lat_center_deg))

    height_px, width_px = mosaic.shape
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(15, 6.2),
        layout="constrained",
        gridspec_kw={"width_ratios": [width_px / height_px, 1]},
    )
    _draw_panel(
        axes[0],
        mosaic,
        mosaic_px,
        craters,
        vmin,
        vmax,
        f"WAC mosaic as stored (equirectangular): {width_px} x {height_px} px",
        float(np.diff(mosaic_x_px)[0]),
    )
    _draw_panel(
        axes[1],
        tile,
        tile_px,
        craters,
        vmin,
        vmax,
        f"Local stereographic tile: {tile.shape[1]} x {tile.shape[0]} px",
        float(np.diff(tile_x_px)[0]),
    )
    axes[1].legend(
        handles=[
            Line2D(
                [],
                [],
                color=COLORS["orange"],
                label=f"Robbins (2018), {args.min_km:g}–{args.max_km:g} km",
            )
        ],
        loc="upper left",
        framealpha=0.8,
    )
    stretch = 1 / np.cos(np.radians(lat_center_deg))
    fig.suptitle(
        f"Same ground at {lat_center_deg:g}°N, {lon_center_deg:g}°E: craters are "
        f"{stretch:.2f}x wider than tall in the mosaic, round in the local tile",
    )

    # PNG only: the figure is mostly raster imagery (see save_figure).
    save_figure(fig, args.out, formats=("png",))


if __name__ == "__main__":
    main()
