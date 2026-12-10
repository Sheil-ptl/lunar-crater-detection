# Lunar Crater Detection

Detects lunar craters in LRO Wide Angle Camera imagery and outputs a georeferenced crater catalog (lat, lon, diameter), scored against the Robbins (2018) global lunar crater database.

**Status: work in progress.** The repo is set up; no models or results yet.

## Planned scope

- Imagery: LROC WAC global mosaic, 100 m/px
- Phase 1: YOLO baseline, craters 1–20 km, latitudes within ±60°
- Phase 2: U-Net rim segmentation + circle fitting, multi-scale for larger craters
- Every model is scored on held-out regions with precision, recall, F1, and location/diameter error

## Set up on a new machine

Tested on Windows 11 (PowerShell). The same steps work on Linux/macOS with the uv install command from the [uv docs](https://docs.astral.sh/uv/getting-started/installation/).

**1. Prerequisites:** [git](https://git-scm.com/) and [uv](https://docs.astral.sh/uv/). Install uv, then restart the terminal so `uv` is found:

```
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

**2. Clone and install.** uv downloads Python 3.12 if needed and creates `.venv/` with the exact versions from `uv.lock`:

```
git clone https://github.com/Sheil-ptl/lunar-crater-detection.git
cd lunar-crater-detection
uv sync
```

**3. Choose a data folder.** Downloaded data and tiles are large (~50 GB later) and never go in git, so they live outside the repo. Create a folder anywhere with enough space and point `CRATERS_DATA_DIR` at it. `setx` makes this permanent; open a new terminal afterwards so it takes effect:

```
mkdir C:\path\to\craters_data
setx CRATERS_DATA_DIR "C:\path\to\craters_data"
```

Check it in the new terminal with `echo $env:CRATERS_DATA_DIR`.

**4. Check it works:**

```
uv run pytest
uv run ruff check .
```

Both should pass with no errors.

**5. Download the data.** Files go into `$CRATERS_DATA_DIR/raw/` and are checked against known SHA-256 checksums, so every machine has identical copies. Re-running skips files that are already there.

```
uv run python scripts/download_data.py --datasets robbins wac mare
```

| Dataset | Size | Source |
|---|---|---|
| `robbins`: Robbins (2018) lunar crater database, 1.3 M craters | 96 MB zip | [USGS Astrogeology](https://astrogeology.usgs.gov/search/map/moon_crater_database_v1_robbins) |
| `wac`: LROC WAC global mosaic, 100 m/px | **6.0 GB** GeoTIFF | [USGS Astrogeology](https://astrogeology.usgs.gov/search/map/moon_lro_lroc_wac_global_morphology_mosaic_100m) |
| `mare`: LROC mare boundary polygons (±65°) | 8.8 MB zip | [LROC RDR](https://data.lroc.im-ldi.com/lroc/view_rdr/SHAPEFILE_LROC_GLOBAL_MARE) |

The WAC download takes a while (progress is logged every 5%). If it's interrupted, delete the leftover `.part` file and run the command again.

Already have the data on another machine? Copy its `raw\` folder (with `robbins\`, `wac\` and `mare\` inside) into the new data folder, e.g. from a USB drive, and run the same command. It skips the download and only verifies the checksums.

Check both loaded by redrawing the figures (saved to `docs/figures/`):

```
uv run python scripts/plot_robbins_sizes.py
uv run python scripts/plot_wac_region.py
```

**6. Check the GPU.** `uv sync` installs PyTorch built for CUDA 13.2 (from PyTorch's own package index, set in `pyproject.toml`). The CUDA runtime comes inside the package, so no CUDA toolkit install is needed, only a recent NVIDIA driver: `nvidia-smi` should show a CUDA version of 13.2 or higher (update the driver from [NVIDIA](https://www.nvidia.com/drivers) if not). Then:

```
nvidia-smi
uv run python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

It should print `True` and the GPU's name. The first training run also downloads the pretrained YOLO weights (a few MB) into `$CRATERS_DATA_DIR\models\`.

**7. Optional: Weights & Biases.** Training logs to W&B only when a config says `tracking: wandb` (the default is `none`, and everything works without an account). To use it, create a free account at [wandb.ai](https://wandb.ai), then log in once per machine and paste the API key when asked:

```
uv run wandb login
```
