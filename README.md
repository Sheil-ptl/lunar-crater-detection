# Lunar Crater Detection

Detects lunar craters in LRO Wide Angle Camera imagery and outputs a georeferenced crater catalog (lat, lon, diameter), scored against the Robbins (2018) global lunar crater database.

**Status: work in progress.** The repo is set up; no models or results yet.

## Planned scope

- Imagery: LROC WAC global mosaic, 100 m/px
- Phase 1: YOLO baseline, craters 1–20 km, latitudes within ±60°
- Phase 2: U-Net rim segmentation + circle fitting, multi-scale for larger craters
- Every model is scored on held-out regions with precision, recall, F1, and location/diameter error

## Setup

Requires [uv](https://docs.astral.sh/uv/).

```
uv sync
uv run pytest
```
