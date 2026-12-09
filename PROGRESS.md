# Progress log

Newest entry first. Format: date, done, decisions, open/unfinished, next.

---

## 2026-12-09 — Desktop set up

**Done:** followed README "Set up on a new machine" on the desktop. Repo at `Desktop\moon_project\lunar-crater-detection`, `uv sync`, data folder `D:\craters_data` (C: has only ~23 GB free) set with `setx`. Downloaded Robbins + WAC; both checksums match. 27 tests + ruff pass. Both figures redrawn: PNGs byte-identical to the laptop's, so the data and code agree across machines.

**Facts:** desktop GPU confirmed: RTX 3060, **12,288 MiB** VRAM, driver 610.88 (closes the "assumed 12 GB" open item).

**Bug caught:** USGS now answers 403 Forbidden to Python's default User-Agent (`Python-urllib/3.x`) on both dataset URLs. Fixed by sending a project User-Agent (`24c06c7`, pushed). Laptop needs `git pull` before its next download.

**Noticed:** redrawing a figure rewrites the SVG's date stamp and random clip-path IDs even when the plot is identical. Restored the committed copy instead of committing that noise.

**Next:** task 1.1, local reprojection of a tile + round-trip tests.

---

## 2026-12-09 — Handoff: laptop → desktop

**Done:** moved the working rules from this laptop's Claude memory into CLAUDE.md ("Working with me"), so desktop sessions follow them too: README setup kept current, `docs/references.md` kept current, ask before pushing. README setup steps tested from a fresh clone of GitHub.

**On the desktop:** follow README "Set up on a new machine". Folder names differ by machine (laptop: `moon_project/lunar/`; desktop: wherever you clone), and that's fine because data is found through `CRATERS_DATA_DIR`. The 6 GB WAC can be copied from the laptop instead of downloaded; `download_data.py` checks the checksum either way.

**Open:** confirm desktop GPU VRAM (`nvidia-smi`; CLAUDE.md assumes 12 GB). PyTorch + CUDA isn't installed yet (comes with the first model task).

---

## 2026-12-08 — Task 0.4: WAC mosaic + first map figure (Phase 0 done)

**Done:** WAC mosaic downloaded (6.0 GB, SHA-256 recorded). `data/wac.py` (`open_wac` checks the radius against IAU 2015; `read_region` cuts a lon/lat window). `geo/crs.py` (Moon CRS from pyproj, lon/lat ↔ map ↔ pixel, true-on-sphere circles and scale-bar distances via `Geod`). Map helpers in `eval/plots.py` (gridlines, north arrow, scale bar). 10 geo tests (27 total). Figure: `docs/figures/wac_robbins_copernicus.png`, 3,759 Robbins craters (1–20 km) around Copernicus, lined up with the imagery.

**Facts:** the WAC GeoTIFF is untiled (1-row strips), uncompressed, uint8, nodata 0, equirectangular on the 1,737.4 km sphere. Reading a 3,000 px region from local disk takes about 1 s, so no conversion needed.

**Decisions:** download the full mosaic rather than stream it (reproducible, fast). Map figures with imagery are PNG only (the SVG was 8.8 MB); noted in CLAUDE.md. Switched `transform * xy` to `transform @ xy` (affine deprecation).

**Noticed:** few Robbins craters on Copernicus's ejecta and floor. Likely real (a young surface buried older craters), so worth a sentence in the write-up rather than a "Robbins gap".

**Next:** task 1.1, local reprojection of a tile (craters round, uniform pixel scale) + round-trip tests.

---

## 2026-12-08 — Task 0.3: Robbins database

**Done:** `data/download.py` (dataset list with URL + SHA-256, download-if-missing, checksum check), `data/robbins.py` (`load_robbins` reads the CSV straight from the zip into the crater schema), `eval/plots.py` (style + PNG/SVG saving), `scripts/download_data.py`, `scripts/plot_robbins_sizes.py`. 10 new tests (17 total). Figure: `docs/figures/robbins_size_distribution.png`.

**Facts from the real file:** 1,296,796 craters, 1–2,492 km. Lat planetocentric; lon 0–360 east (some at exactly 360), now wrapped to −180…180. 99.5% of craters (globally) are in the 1–20 km Phase 1 range.

**Decisions:** use the circle-fit columns (`*_CIRC_IMG`), since models output circles. Keep `crater_id` as an extra column for tracing matches. No cache format yet (loading takes ~10 s).

**Bug caught:** `np.logspace` rounded the top bin edge below the max diameter, so the largest crater was dropped from the histogram. Fixed by pinning the edges, with a check that counts sum to n.

**Next:** task 0.4, the WAC mosaic: download, open with rasterio, first map figure with Robbins overlaid.

---

## 2026-12-08 — Task 0.2: config, logging, data folder

**Done:** `src/craters/config.py` (`load_config`, `get_data_dir`), `src/craters/log.py` (`setup_logging`), `configs/base.yaml` (seed, tracking, log_level), `tests/test_config.py` (6 tests, all pass). Added `pyyaml`. README now has a step for setting `CRATERS_DATA_DIR`.

**Decisions:**
- Configs load as plain dicts; no inheritance/merging until a second config needs it.
- Laptop data folder: `moon_project/craters_data` (next to the repo, outside git), set with `setx`.
- README "Set up on a new machine" is updated in every task that adds a setup step.
- Seeding code waits for torch; the seed value is already in the config.

**Next:** task 0.3, download and load Robbins, convert to the crater schema, size histogram.

---

## 2026-12-08 — Task 0.1: repo setup

**Done:** git repo in `lunar/` (branch `main`, remote `Sheil-ptl/lunar-crater-detection`). uv installed on the laptop; Python 3.12 pinned. `pyproject.toml` (package `craters`, src layout, ruff + pytest config), `.gitignore`, README stub, one smoke test. `pytest` and `ruff` pass.

**Decisions:**
- Repo root is `lunar/` (the outer `moon_project/` is just a folder).
- Runtime dependencies get added in the task that first needs them; PyTorch + CUDA index setup waits until the first model task.

**Open:** confirm 3060 VRAM (assumed 12 GB). uv still needs installing on the desktop.

**Next:** task 0.2, config loader + logging + `CRATERS_DATA_DIR`.

---

## 2026-12-08 — Project planning (CLAUDE.md)

**Done:** Wrote CLAUDE.md section by section. No code yet.

**Decisions:**
- Imagery: LROC WAC 100 m/px. LOLA elevation is a later add-on; poles are a later add-on; Mars is the stretch goal.
- Every tile is reprojected to a local projection centered on it (craters stay round). Phases 1–2 stay within ±60° because of polar lighting.
- Phase 1 cap: single scale, craters 1–20 km, 512 px tiles at 50% overlap. The multi-scale pyramid comes in Phase 2.
- Phase 2 circle fitting in stages: template matching → least-squares refinement → Hough (all three are kept).
- Evaluation reports three matching criteria: strict (headline), IoU ≥ 0.5 + mAP, DeepMoon (only for the DeepMoon comparison). 100 false positives hand-checked per model.
- Tools: uv, Python 3.12, rasterio/pyproj (no system GDAL), Ultralytics YOLO, segmentation_models_pytorch, W&B (off by default).
- Hardware: desktop RTX 3060 = training, laptop 3050 Ti (4 GB) = development, Kaggle = overflow.
- Git: commit to main, branch only for risky work, `feat/`-style prefixes.
- LinkedIn: one post near the end. Write-ups also go on the portfolio site once it's live.

**Open:** confirm 3060 VRAM (assumed 12 GB).

**Next:** task 0.1, setting up the repo.
