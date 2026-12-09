"""Figure + table: the train / val / test regions on a whole-Moon map, with mare outlines.

Each split's longitude bands are shaded; dropped tiles (band edges, latitude
limit) are drawn as red dots at their centres, so the gaps show.
The summary table (tiles, share on mare, main maria per split) is printed and
saved next to the figure as CSV.

Example:
    uv run python scripts/plot_splits.py
"""

import argparse
import logging

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from matplotlib.lines import Line2D

from craters.config import load_config
from craters.data.mare import load_mare, on_mare
from craters.data.wac import open_wac
from craters.eval.plots import (
    COLORS,
    add_north_arrow,
    add_scale_bar,
    save_figure,
    set_style,
    style_map_axes,
)
from craters.log import setup_logging
from craters.tiling.grid import tile_grid
from craters.tiling.splits import SPLITS, assign_splits, split_bands

logger = logging.getLogger(__name__)

SPLIT_COLORS = {"train": COLORS["blue"], "val": COLORS["orange"], "test": COLORS["green"]}
DROPPED_COLOR = COLORS["vermillion"]
# Whole-Moon background: the 109,164 px wide mosaic read at 1/40 resolution.
BACKGROUND_DECIMATION = 40


def _main_maria(tiles: pd.DataFrame, mare: gpd.GeoDataFrame, n: int = 3) -> str:
    """Names of the maria with the most tile centres in this set, most first."""
    points = gpd.GeoDataFrame(
        geometry=gpd.points_from_xy(tiles["lon_center_deg"], tiles["lat_center_deg"]),
        crs=mare.crs,
    )
    hits = gpd.sjoin(points, mare[["mare_name", "geometry"]], predicate="within")
    names = hits.drop_duplicates(subset=hits.index.name)["mare_name"].value_counts()
    return ", ".join(names.index[:n]) if len(names) else "-"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--splits", default="configs/splits.yaml")
    parser.add_argument("--out", default="docs/figures/splits")
    args = parser.parse_args()

    setup_logging()
    set_style()
    config = load_config(args.config)
    splits_config = load_config(args.splits)
    tile_size_px, pixel_size_m = config["tile_size_px"], config["pixel_size_m"]
    lat_limit_deg = splits_config["lat_limit_deg"]

    # Rows a little past the limit, so the tiles dropped for latitude show up.
    grid = tile_grid(
        -180.0,
        180.0,
        -lat_limit_deg - 1.0,
        lat_limit_deg + 1.0,
        tile_size_px,
        pixel_size_m,
        config["tile_overlap"],
    )
    grid = assign_splits(
        grid,
        split_bands(splits_config["held_out"]),
        tile_size_px,
        pixel_size_m,
        lat_limit_deg,
    )
    mare = load_mare()
    grid["on_mare"] = on_mare(mare, grid["lon_center_deg"], grid["lat_center_deg"])

    # --- Summary table --------------------------------------------------------
    kept = grid[grid["split"] != ""]
    rows = []
    for split in SPLITS:
        tiles = kept[kept["split"] == split]
        rows.append(
            {
                "split": split,
                "tiles": len(tiles),
                "pct_of_kept_tiles": round(100 * len(tiles) / len(kept), 1),
                "pct_tiles_on_mare": round(100 * tiles["on_mare"].mean(), 1),
                "main_maria": _main_maria(tiles, mare),
            }
        )
    rows.append(
        {
            "split": "all kept",
            "tiles": len(kept),
            "pct_of_kept_tiles": 100.0,
            "pct_tiles_on_mare": round(100 * kept["on_mare"].mean(), 1),
            "main_maria": "",
        }
    )
    for reason in ("boundary", "latitude"):
        rows.append(
            {
                "split": f"dropped ({reason})",
                "tiles": int((grid["drop_reason"] == reason).sum()),
                "pct_of_kept_tiles": np.nan,
                "pct_tiles_on_mare": np.nan,
                "main_maria": "",
            }
        )
    summary = pd.DataFrame(rows)
    summary.to_csv(f"{args.out}_summary.csv", index=False)
    print(summary.to_string(index=False))

    # --- Figure ---------------------------------------------------------------
    with open_wac() as src:
        out_shape = (src.height // BACKGROUND_DECIMATION, src.width // BACKGROUND_DECIMATION)
        # Reading at a reduced shape makes GDAL skip rows/columns, so the whole
        # 6 GB mosaic never has to be in memory.
        image = src.read(1, out_shape=out_shape, resampling=rasterio.enums.Resampling.average)

    fig, ax = plt.subplots(figsize=(16, 8.5), layout="constrained")
    vmin, vmax = np.percentile(image[image > 0], [1, 99])
    ax.imshow(image, cmap="gray", vmin=vmin, vmax=vmax, extent=(-180, 180, -90, 90))

    # Each split's bands as translucent blocks between the latitude limits. A
    # band running past +180 (train wraps round) is drawn as two blocks.
    bands = split_bands(splits_config["held_out"])
    for split in SPLITS:
        for start_deg, width_deg in bands[split]:
            end_deg = start_deg + width_deg
            pieces = [(start_deg, min(end_deg, 180.0))]
            if end_deg > 180.0:
                pieces.append((-180.0, end_deg - 360.0))
            for lon_from, lon_to in pieces:
                ax.fill_between(
                    [lon_from, lon_to],
                    -lat_limit_deg,
                    lat_limit_deg,
                    color=SPLIT_COLORS[split],
                    alpha=0.28,
                    linewidth=0,
                )
    dropped = grid[grid["split"] == ""]
    ax.scatter(
        dropped["lon_center_deg"],
        dropped["lat_center_deg"],
        s=2.5,
        color=DROPPED_COLOR,
        alpha=0.9,
        linewidths=0,
        rasterized=True,
    )
    mare.boundary.plot(ax=ax, color="white", linewidth=0.5, alpha=0.9)
    for lat in (-lat_limit_deg, lat_limit_deg):
        ax.axhline(lat, color=COLORS["yellow"], linestyle="--", linewidth=1)

    ax.set_xlim(-180, 180)
    ax.set_ylim(-70, 70)
    ax.set_xticks(np.arange(-180, 181, 30))
    ax.set_yticks(np.arange(-60, 61, 30))
    style_map_axes(ax, lat_center_deg=0.0)
    add_north_arrow(ax, x_frac=0.97, y_frac=0.83)
    add_scale_bar(ax, 1000.0, x_frac=0.02, y_frac=0.04)

    by_split = summary.set_index("split")
    handles = [
        Line2D(
            [],
            [],
            marker="s",
            linestyle="",
            color=SPLIT_COLORS[split],
            label=f"{split}: {by_split.loc[split, 'tiles']:,} tiles, "
            f"{by_split.loc[split, 'pct_tiles_on_mare']:g}% on mare",
        )
        for split in SPLITS
    ]
    n_dropped = len(dropped)
    handles += [
        Line2D(
            [],
            [],
            marker="s",
            linestyle="",
            color=DROPPED_COLOR,
            label=f"dropped: {n_dropped:,} (band edges, ±{lat_limit_deg:g}° limit)",
        ),
        Line2D([], [], color="white", label="Mare outlines (LROC, Nelson et al. 2014)"),
    ]
    leg = ax.legend(handles=handles, loc="lower right", framealpha=0.85, fontsize=9)
    leg.get_frame().set_facecolor("#333333")
    for text in leg.get_texts():
        text.set_color("white")
    ax.set_title(
        "Train / val / test longitude bands; a tile is kept only if it lies entirely "
        "inside its split's band (red = dropped tile centres)"
    )

    # PNG only: the figure is mostly raster imagery (see save_figure).
    save_figure(fig, args.out, formats=("png",))


if __name__ == "__main__":
    main()
