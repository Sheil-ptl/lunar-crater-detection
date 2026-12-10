# Progress log

Newest entry first. Format: date, done, decisions and why (one bullet per choice, with the reason and the alternative), bugs caught, open/unfinished, next. See CLAUDE.md "Progress log".

---

## 2026-12-10 — Task 1.5: YOLO debug run + W&B switch

**Done:** Installed PyTorch 2.15 (CUDA 13.2 build, from PyTorch's index via `pyproject.toml`), Ultralytics 8.4, wandb. `src/craters/runs.py` (run ID, seeds, `results/<run_id>/` with `config.yaml` + `run_info.json`), `src/craters/tiling/subset.py` (`write_training_dataset`), `src/craters/models/yolo/train.py` (`train_yolo`, `check_tracking`), `scripts/train.py` (`--config`, `--tracking`). Configs `phase1_yolo_debug.yaml` and `phase1_yolo.yaml` (starting values for 1.6). 14 new tests (107 total). README setup steps 6 (GPU check) and 7 (W&B login); `references.md` training entries. Debug runs (300 train + 100 val tiles, YOLO26n, 5 epochs, batch 8): ~2–3 min each, ~4.8 GB GPU memory. One with `tracking: none` (no W&B files created), one with `--tracking wandb` (curves and sample images synced to the `lunar-crater-detection` W&B project). Debug runs are kept out of git (`results/*debug*/`).

**Decisions and why (for explaining later):**
- *YOLO26 nano for the debug run:* YOLO26 is the current Ultralytics model (its default in 8.4); nano is the smallest, enough to prove the pipeline. Model size for the real run is chosen in 1.6.
- *Debug subset from the built tiles (not a new tile set):* a seeded random 300 + 100 from the phase1 lists costs two small text files; random picks spread across every band of a split in proportion to its size.
- *Training's dataset file lists only train and val:* the tile set's own `dataset.yaml` has test too; training is given `dataset_<name>.yaml` without it, so no training run can touch a test tile by mistake. Tested.
- *Run ID = date-time + name + git commit (+ `-dirty`):* time avoids same-day collisions; `-dirty` flags runs whose code wasn't committed, because then the hash alone doesn't describe what ran. The run folder is never reused.
- *`max_det: 1000` (Ultralytics default 300):* the busiest phase1 tile has 338 labelled craters and 16 tiles have more than 300, so 300 would cap recall exactly on the densest tiles.
- *No zoom augmentation (`scale: 0`, default 0.5):* zooming would make a labelled 15 km crater look like an unlabelled 25 km one (and the reverse at 1 km), contradicting the 1–20 km size rule the labels follow.
- *Flips both ways (`fliplr`, `flipud` 0.5):* craters have no up or down, and the sun comes from either side across the mosaic. *No hue/saturation changes:* the imagery is grayscale.
- *`close_mosaic: 2` in the debug config only:* the default 10 would switch mosaic augmentation off for the whole 5-epoch run; 2 exercises both modes.
- *W&B run started by our code, not Ultralytics:* so it's named with our run ID in our project (Ultralytics would name the project after the save path). Ultralytics' own W&B setting is set every run, not trusted from a previous run.
- *`--tracking` command-line override:* switch W&B on for one run without editing the config; the run's config copy records the value used.
- *Pretrained weights in `$CRATERS_DATA_DIR/models/`:* weights aren't code; Ultralytics' `weights_dir` setting points there so its AMP self-check doesn't download another copy into the repo.

**Facts:** the two debug runs (same seed, W&B off and on) gave identical metrics, epoch by epoch, so runs repeat exactly. mAP50 rose from 0.16 to 0.53 in 5 epochs (meaningless as a result, but shows learning). Ultralytics warned of slow image reads (~4–5 MB/s) from the D: hard drive.

**Open (for 1.6):** at this speed a full epoch (~41k train + val tiles) may take 30+ min; test copying the tile set to the C: SSD (6.1 GB) or caching, then pick model size, batch and epochs. Make the W&B project public (W&B settings) and link it from the README.

**Next:** task 1.6, full YOLO training on the desktop.

---

## 2026-12-09 — Task 1.4b: full Phase 1 tile set (parallel, resumable)

**Done:** `tiling/build.py` (`TileSettings`, `build_tile_set`, `write_dataset_yaml`): builds every tile in the ±60° grid with worker processes, writes PNG + YOLO `.txt` per tile, then `tiles.parquet`, `craters.parquet`, `train.txt` / `val.txt` / `test.txt` and `dataset.yaml`. `scripts/make_tiles.py` rewritten (`--name`, `--splits`, `--workers`, `--overwrite` | `--resume`). Thin-gap fill in `geo/local.py` (`fill_small_gaps`). 7 new tests (93 total), including serial = parallel and resume on a synthetic mosaic. Built `processed/tiles/phase1` (summary from the build log, `phase1_rebuild.log`): 47,633 tiles (train 34,914, val 6,363, test 6,356), 3,916,770 labels (train 2,836,082, val 477,665, test 603,023), 323,739 clipped, 360,234 edge craters dropped, 15 tiles with no craters, 0 tiles with no-data. ~24 min with 8 workers, ~6.1 GB of PNGs, `craters.parquet` 129 MB.

**Decisions and why (for explaining later):**
- *One worker task per grid row (not per tile):* the WAC GeoTIFF isn't internally tiled, so it's read in full-width strips. Tiles in one row read the same strips, so a worker keeps them in GDAL's cache instead of every tile re-reading the HDD. Rows also make natural checkpoints.
- *Resumable by per-row part files:* each finished row writes its labels and tile table to `parts/` (written to a temp name, then renamed, so a crash never leaves half a file). `--resume` skips rows whose parts exist. A 20+ min build on a home PC can be interrupted without starting over.
- *`build_settings.json` check:* `--resume` refuses if the tile settings differ from the ones the set was started with, so a set can't silently mix two settings.
- *8 workers, 256 MB GDAL cache each:* 12 CPUs and 16 GB RAM; leaves headroom for the OS and the main process. The HDD, not the CPU, is the limit beyond that.
- *Parquet (not CSV) for the tables:* 3.9 M label rows; Parquet keeps types (no float noise, see 1.3), is much smaller and loads fast. Needs `pyarrow` (added in 1.4a).
- *Split lists + `dataset.yaml` (not split folders):* images stay in one folder; Ultralytics reads `train.txt` etc. listing image paths. Changing a split never moves 6 GB of files.
- *Spawn workers + `with` blocks for the mosaic and GDAL env:* same behaviour on Windows and Linux; closes the dataset cleanly (see bug 1).
- *Fill gaps ≤ 2 px from neighbours, leave bigger holes and warn:* see bug 2. Big holes would be real missing imagery and must stay visible, not painted over. The 2 px limit is a property of this mosaic, not a tuning knob, so it's a constant in `geo/local.py`, not in config.

**Bugs caught:** (1) "Error in sys.excepthook" at exit after a serial build: the GDAL environment and the open mosaic leaked past the end of the build. Fixed by opening both in `with` blocks. (2) First full build: 232 train tiles at lon ±180° had a thin no-data line (5,788 px, all within 6 m of the 180° meridian). Cause: the WAC mosaic is 109,164 px × 100 m, about 6 m short of the full circumference (2πR), so there's a sliver with no imagery. A model could learn that black line as a rim or shadow. Fixed with `fill_small_gaps`; rebuilt, 0 tiles with no-data.

**Next:** task 1.5, YOLO debug run on the laptop (`phase1_yolo_debug.yaml`), W&B switch working.

---

## 2026-12-09 — Task 1.4a: train/val/test regions + mare map

**Done:** LROC mare map added as dataset `mare` (`data/mare.py`: `load_mare`, `on_mare`). `tiling/splits.py` (`split_bands`, `assign_splits`). `configs/splits.yaml` (bands + the why). `scripts/plot_splits.py` → `docs/figures/splits.png` + `docs/figures/splits_summary.csv`. Bounded the per-tile caches (`lru_cache(1024)`). Added `geopandas`, `shapely`, `pyarrow`, `certifi`. 11 new tests (86 total). README setup and `references.md` updated.

**Decisions and why (for explaining later):**
- *Whole-footprint rule (not "tile centre in band" + a separate gap):* a tile is in a split only if every pixel is inside that split's band, so tiles from different splits can't share a pixel, by construction. Tiles straddling an edge are dropped. Tested by checking footprint polygons across a band edge never overlap.
- *Two bands per held-out split (not one):* maria are almost all on the near side, the far side is nearly all dense highlands. One near-side band + one far-side band per split means test covers both terrains, so the headline number and the maria-vs-highlands numbers are honest. Cost: 8 band edges instead of 4 (more tiles dropped, still ~6%).
- *Band edges chosen by measured mare share:* a 25° near-side band ranges from ~12% to ~63% mare, so edges matter. First val band [−65, −40] was the heart of Procellarum (val ended up ~30% mare); moved to [−85, −60] so train/val/test are all close to the overall share (see the summary CSV). Test kept at [20, 45] + [150, 175].
- *Latitude limit applies to the whole tile:* a tile reaching past ±60° is dropped, same idea as the band rule.
- *LROC mare map (not the USGS Unified Geologic Map):* made for exactly this (mare outlines only), digitised on the same WAC mosaic, 8.75 MB vs a 224 MB all-units archive; covers ±65° (our limit is ±60°).
- *Repair invalid polygons on load (`make_valid`), logged:* 7 of 644 outlines cross themselves; point-in-polygon on those can give wrong answers.
- *Speed shortcut in `assign_splits`:* a conservative box around each tile decides most tiles without projecting the footprint (6 min → 30 s). Tested to give identical results to the exact test, tile for tile.

**Bugs caught:** (1) Python couldn't download from the LROC server: "certificate has expired". The server's certificate is valid (to Jan 2027); an outdated root in this desktop's Windows certificate store broke Python's chain check (curl uses Windows' own TLS and worked). Fixed by checking certificates against `certifi`'s bundle in `download.py`: verification stays on, same behaviour on every machine, SHA-256 still checks the file. (2) The mare README says `AREA_KM`; the file has `Area_km`. (3) First splits figure drew splits as faint dots, unreadable; now shaded bands + red dropped tiles.

**Approved:** band edges approved by Sheil on 2026-12-09. They're the test regions: fixed from now on, never tuned on.

**Next:** task 1.4b, build the full tile set: parallel workers, resumable, `craters.parquet`, `dataset.yaml` + split lists.

---

## 2026-12-09 — Task 1.3: Robbins → tile labels (circles + YOLO boxes)

**Done:** `tiling/labels.py` (`tile_labels`: Robbins → circles in tile pixels with size/edge rules; `yolo_lines` / `parse_yolo_lines`), `tiling/write.py` (PNG + YOLO `.txt` + `tiles.csv` + `craters.csv`), `scripts/make_tiles.py`, `scripts/plot_tile_labels.py`. Config: `label_min_km`, `label_max_km`, `min_visible_fraction`. Added `pillow`. 9 new tests (75 total). Dev set built: `processed/tiles/dev_copernicus` (28 tiles, 1,176 labels: 1,065 whole, 111 clipped, 106 edge craters dropped; 3.7 MB; ~8 s). Figure: `docs/figures/tile_labels.png` (mare, highlands, near Copernicus, 55°N).

**Decisions and why (for explaining later):**
- *Box = square of side diameter around the projected centre (not the projected outline's bounding box):* stereographic keeps craters round and its scale error is ~0.01%, so centre ± radius is effectively exact. A test confirms it matches the true outline's box within 0.05 px, even at 55°N near a tile corner.
- *Edge craters kept with clipped boxes if ≥ 50% of the box is inside (not "whole craters only"):* an unlabelled visible half-crater would teach the model "this rim is not a crater". Below 50% there's too little to recognise. Safe because of the 50% overlap: every crater ≤ 20 km is whole in some tile, so at prediction (1.7) detections touching a tile edge can be ignored. Matches how Ultralytics clips boxes itself.
- *Label exactly 1–20 km; others stay unlabelled in the image:* CLAUDE.md Phase 1 rule. A 25 km crater teaching "don't detect" is what Phase 1 wants. Known rough edge: a 0.9 km crater next to a 1.0 km one is treated differently; evaluation's ±10% buffer covers it.
- *PNG (not JPEG, not GeoTIFF):* lossless, so no compression artifacts on sharp rims (JPEG's weakness). Georeferencing is recomputed exactly from the tile centre, so GeoTIFF would add nothing. YOLO reads grayscale PNG as 3 identical channels (the CLAUDE.md rule).
- *Circles (`craters.csv`) are the source of truth, YOLO `.txt` is an export:* U-Net rim rings (2.3) and evaluation need circles. `crater_id` traces each label to its Robbins row.
- *`make_tiles.py` refuses to write into an existing set unless `--overwrite` (which deletes it first):* otherwise a smaller re-run would leave stale tiles that aren't in `tiles.csv`.
- *Labels stay in `base.yaml` for now:* one config is enough until 1.5 needs a debug config.

**Bugs caught:** (1) A whole crater's visible fraction came out as 0.9999999999999996, so the summary counted 635 of 1,176 labels as "clipped" (really 111). Fixed by rounding the fraction to 6 decimals; CSVs written with 6 decimals too (hid float noise like −25.45900000000006). (2) A test crater placed exactly on the tile edge landed a hair outside after the projection round trip; moved the test to 0.5 px inside rather than loosening the rule.

**Facts:** craters away from the region border appear in exactly 4 tiles (50% overlap in both directions) and are whole in at least one. Figure check: boxes line up with craters in all four tiles. Mare tiles have many unlabelled pits < 1 km (correct by the size rule). The rough ground near Copernicus has few labels: the Robbins gap on young surfaces (noted in 0.4), expect "false positives" there that are real craters.

**Next:** task 1.4, choose train/val/test longitude bands (maria and highlands in each, a gap between bands so overlapping tiles can't leak), build the full tile set. Bound the `local_crs` / transformer caches first (see 1.2 Open).

---

## 2026-12-09 — Task 1.2: global tile grid at 50% overlap

**Done:** `tiling/grid.py`: `tile_grid(region, ...)` → table of `tile_id, row, col, lon_center_deg, lat_center_deg`; `tile_footprint_lonlat` (tile outline through its own projection); `tile_stride_m`. `tile_overlap: 0.5` in `configs/base.yaml`. 18 new tests (66 total). Figure: `docs/figures/tile_grid.png` (28 tiles west of Copernicus, one 2×2 block of neighbours highlighted).

**Decisions and why (for explaining later):**
- *A tile is just a centre point:* each tile gets its own local map (task 1.1), so the centre fully describes it. The grid only has to decide where centres go.
- *Stride 25.6 km (half a tile = 50% overlap):* along each axis, 51.2 km windows every 25.6 km means any interval up to 25.6 km fits whole in one window. That's the margin above the 20 km Phase 1 cap.
- *Rows at constant latitude, 25.6 km apart, row 0 on the equator:* simple, and north-south spacing is exact (ground distance along a meridian = R × angle).
- *Each row split evenly round the whole Moon (tile count rounded up):* spacing in a row is never more than 25.6 km (so overlap is never less than 50%), and the last tile meets the first at ±180° with no leftover sliver. Rows near the poles get fewer tiles.
- *One fixed global grid, not one per region:* the same spot always gets the same tile and `tile_id` (e.g. `r+010_c184`), whatever region is asked for. Splits (1.4) and any cached tiles stay consistent.
- *Region membership by tile centre:* each tile belongs to exactly one region. Tiles near a border still overlap the neighbour region's ground; the gap between split bands is 1.4's job.

**Facts:** columns don't line up between rows (each row has its own tile count, e.g. 423 at 7.6°N vs 422 at 8.4°N), so tiles form a brick pattern, and `col` only means something within its own row. Coverage, tested: 300 random 20 km craters per latitude (0°, 30°, −45°, 59°) are each whole in at least one tile. Sampled check (400 craters, not a proof): up to 25.5 km always fits, from the equator to 59°.

**Open:** `local_crs` and the pyproj transformer cache in `geo/crs.py` use unbounded `@cache`, one entry per tile. Fine for a region; for the full ±60° set (~50k tiles) switch to a bounded `lru_cache` in 1.4. Regions crossing lon ±180° are rejected for now (tiles near ±180° work, see 1.1).

**Next:** task 1.3, Robbins → YOLO boxes per tile (1–20 km) + figure of boxes on sample tiles. Includes deciding the tile image/label file format (`make_tiles.py`).

---

## 2026-12-09 — Task 1.1: per-tile local reprojection

**Done:** `geo/local.py`: `local_crs` (stereographic centred on a tile), `tile_transform` (pixel ↔ metres, centre at pixel 256,256), `reproject_tile` (WAC → 512×512 local tile). Pixel ↔ lat/lon reuses `crs.py`'s functions with the tile's CRS, so there's one conversion path for every grid. Tile settings in `configs/base.yaml`. Pixel-space gridline/scale-bar helpers in `eval/plots.py`. 21 new tests (48 total). Figure: `docs/figures/local_reprojection.png` (55.5°N, 154°E: mosaic vs tile). Real WAC tile: ~0.1–0.8 s each.

**Decisions and why (for explaining later):**
- *Why reproject at all:* WAC pixels are 100 m north-south but only 100·cos(lat) m east-west, so craters are stretched 1/cos(lat) (1.77× at 55.5°). A model would see the same crater differently at every latitude.
- *Why stereographic (not orthographic):* it's conformal, so any circle on the sphere comes out as an exact circle. Craters are round by construction, not just close to round. Scale grows by 1 + (dist/2R)² away from the centre: +0.011% at a tile corner (~0.01 px on a 100 px crater). Orthographic would also be fine at this size, but "exactly round" is easier to defend and to test.
- *Why centre each tile on its own point:* distortion grows with distance from the projection centre, so a per-tile centre keeps it at its minimum. North is straight up at the centre.
- *Why 100 m/px:* the WAC's native resolution; no invented detail, no thrown-away detail.
- *Why bilinear:* smooth, and doesn't add bright/dark halos next to sharp rims the way cubic/lanczos can (halos could look like rims to a model).
- *Why keep uint8, 0 = no data:* same as the WAC; a tile with missing pixels logs a warning instead of passing silently.

**Bug caught:** tiles crossing lon ±180° came out smeared. GDAL guesses the resampling scale from the width of the mosaic it reads; that window is the whole mosaic for such tiles, so it guessed ~40× downsampling and widened its filter. Fixed by passing the true scale (`XSCALE`/`YSCALE`, measured from the ground size of one mosaic pixel at the tile centre; for the WAC that's cos(lat) and 1). Test: a dot painted just across the line lands within 0.5 px of where the projection says.

**Tests check:** tile centre → pixel (256, 256); pixel → lat/lon → pixel round trip (1e-6 px) from equator to ±60° and across ±180°; every neighbouring pixel pair is 100 m apart (±0.02%) across the tile; a 10 km crater at 55°N is round (ratio 1 ± 1e-4) and 100 px wide in the tile but 1.75× wide in the mosaic; synthetic-mosaic reprojection places dots correctly (no 6 GB file needed).

**Next:** task 1.2, 512 px tiles at 50% overlap over a small region + tile-grid figure.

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
