"""Figure: YOLO label boxes drawn on four sample tiles, to check the labels by eye.

The boxes are drawn from the YOLO text lines themselves (the exact format
written to labels/*.txt), so the figure checks the export, not just the circles.

Example:
    uv run python scripts/plot_tile_labels.py
"""

import argparse
import logging

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from craters.config import load_config
from craters.data.robbins import load_robbins
from craters.data.wac import open_wac
from craters.eval.plots import (
    COLORS,
    add_graticule_px,
    add_north_arrow,
    add_scale_bar_px,
    save_figure,
    set_style,
)
from craters.geo.crs import lonlat_to_pixel, pixel_to_lonlat
from craters.geo.local import reproject_tile
from craters.log import setup_logging
from craters.tiling.grid import tile_grid
from craters.tiling.labels import parse_yolo_lines, tile_labels, yolo_lines

logger = logging.getLogger(__name__)

# (name, lon, lat): mare and highlands look very different (crater density,
# brightness); the high-latitude tile has low sun and long shadows.
SAMPLES = [
    ("Mare Imbrium", -16.0, 33.0),
    ("Southern highlands", 5.0, -30.0),
    ("Near Copernicus", -22.0, 8.0),
    ("Far-side highlands, 55°N", 154.0, 55.5),
]
SCALE_BAR_KM = 10.0
GRID_STEP_DEG = 0.5


def _nearest_tile(lon_deg, lat_deg, config):
    """The grid tile whose centre is closest to (lon, lat)."""
    grid = tile_grid(
        lon_deg - 1.5,
        lon_deg + 1.5,
        lat_deg - 1.0,
        lat_deg + 1.0,
        config["tile_size_px"],
        config["pixel_size_m"],
        config["tile_overlap"],
    )
    dist = np.hypot(
        (grid["lon_center_deg"] - lon_deg) * np.cos(np.radians(lat_deg)),
        grid["lat_center_deg"] - lat_deg,
    )
    return grid.loc[dist.idxmin()]


def _format_place(lon_deg, lat_deg):
    lat_text = f"{abs(lat_deg):.1f}°{'N' if lat_deg >= 0 else 'S'}"
    lon_text = f"{abs(lon_deg):.1f}°{'E' if lon_deg >= 0 else 'W'}"
    return f"{lat_text} {lon_text}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--out", default="docs/figures/tile_labels")
    args = parser.parse_args()

    setup_logging()
    set_style()
    config = load_config(args.config)
    size_px = config["tile_size_px"]
    robbins = load_robbins()

    fig, axes = plt.subplots(2, 2, figsize=(12, 12.5), layout="constrained")
    with open_wac() as src:
        for ax, (name, lon_deg, lat_deg) in zip(axes.ravel(), SAMPLES, strict=True):
            tile = _nearest_tile(lon_deg, lat_deg, config)
            image, crs, transform = reproject_tile(
                src,
                tile.lon_center_deg,
                tile.lat_center_deg,
                size_px,
                config["pixel_size_m"],
                config["resampling"],
            )
            labels, n_dropped = tile_labels(
                robbins,
                tile.lon_center_deg,
                tile.lat_center_deg,
                size_px,
                config["pixel_size_m"],
                config["label_min_km"],
                config["label_max_km"],
                config["min_visible_fraction"],
            )
            boxes = parse_yolo_lines(yolo_lines(labels, size_px))

            vmin, vmax = np.percentile(image[image > 0], [1, 99])
            ax.imshow(image, cmap="gray", vmin=vmin, vmax=vmax, extent=(0, size_px, size_px, 0))
            # Box lines are in tile fractions; scale back to pixels to draw.
            for (_, x_c, y_c, width, height), clipped in zip(
                boxes, labels["visible_fraction"] < 1, strict=True
            ):
                ax.add_patch(
                    Rectangle(
                        ((x_c - width / 2) * size_px, (y_c - height / 2) * size_px),
                        width * size_px,
                        height * size_px,
                        fill=False,
                        edgecolor=COLORS["sky"] if clipped else COLORS["orange"],
                        linewidth=1.0,
                    )
                )

            # Gridlines: every GRID_STEP_DEG across the tile's lon/lat range.
            corner_lon, corner_lat = pixel_to_lonlat(
                crs,
                transform,
                np.array([0, size_px, 0, size_px]),
                np.array([0, 0, size_px, size_px]),
            )
            lon_lines = np.arange(
                np.ceil(corner_lon.min() / GRID_STEP_DEG) * GRID_STEP_DEG,
                corner_lon.max(),
                GRID_STEP_DEG,
            )
            lat_lines = np.arange(
                np.ceil(corner_lat.min() / GRID_STEP_DEG) * GRID_STEP_DEG,
                corner_lat.max(),
                GRID_STEP_DEG,
            )
            add_graticule_px(
                ax,
                lambda lon, lat, crs=crs, transform=transform: lonlat_to_pixel(
                    crs, transform, lon, lat
                ),
                lon_lines,
                lat_lines,
                size_px,
                size_px,
            )
            add_north_arrow(ax)
            # Local tiles are 100 m/px everywhere, so the bar is a fixed pixel length.
            add_scale_bar_px(
                ax, SCALE_BAR_KM * 1000 / config["pixel_size_m"], f"{SCALE_BAR_KM:g} km"
            )
            n_clipped = int((labels["visible_fraction"] < 1).sum())
            ax.set_title(
                f"{name} ({_format_place(tile.lon_center_deg, tile.lat_center_deg)}), "
                f"tile {tile.tile_id}\n{len(labels)} labels: {len(labels) - n_clipped} whole, "
                f"{n_clipped} clipped; {n_dropped} dropped (< "
                f"{100 * config['min_visible_fraction']:.0f}% visible)",
                fontsize=11,
            )
            logger.info("%s: %s, %d labels", name, tile.tile_id, len(labels))

    fig.legend(
        handles=[
            Line2D([], [], color=COLORS["orange"], label="Whole crater box"),
            Line2D([], [], color=COLORS["sky"], label="Box clipped at tile edge"),
        ],
        loc="lower center",
        ncols=2,
        bbox_to_anchor=(0.5, -0.03),
    )
    fig.suptitle(
        f"YOLO labels from Robbins (2018), {config['label_min_km']:g}–"
        f"{config['label_max_km']:g} km, on {size_px} px local tiles (100 m/px)"
    )
    # PNG only: the figure is mostly raster imagery (see save_figure).
    save_figure(fig, args.out, formats=("png",))


if __name__ == "__main__":
    main()
