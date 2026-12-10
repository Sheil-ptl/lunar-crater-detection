# Lunar Crater Detection — Sheil Patel

Detects lunar craters in LRO imagery and outputs a georeferenced crater catalog (lat, lon, diameter), validated against the Robbins (2018) global lunar crater database.

**Main portfolio project.** Audience: recruiters and hiring managers in geospatial, space and ML roles. Results, figures and write-ups matter as much as the code, so every phase ends with something showable (metrics table, figures, short write-up).

Full-scale project, built a little every day; timeline is flexible.

- **Phase 1:** YOLO baseline (bounding boxes → circles), 1–20 km craters, single scale.
- **Phase 2:** U-Net segmentation + circle fitting (template matching → least-squares refinement → Hough comparison). Multi-scale pyramid for all crater sizes. Compared head-to-head with YOLO on the same test tiles and metrics.
- **Later add-ons:** LOLA elevation fusion (does elevation beat optical-only?); polar regions beyond ±60°.
- **Stretch:** Moon → Mars generalization (zero-shot, then fine-tuned).

## Goals & success criteria

**Core deliverable:** one command takes a georeferenced image region and outputs a crater catalog (CSV + GeoPackage) with `lat, lon, diameter_km, confidence`. The run must be reproducible from a clean clone.

**Success means:**
- **Measured, not eyeballed.** Every model is scored against Robbins (2018) on held-out regions it never saw in training. Scores are precision, recall and F1, plus median location and diameter error.
- **Phase 1 done:** YOLO baseline scored on 1–20 km craters, with a metrics table and example detection figures.
- **Phase 2 done:** U-Net scored with each circle-fitting stage (template, + LSQ refine, Hough), and YOLO re-run on the multi-scale pyramid. All reported on the same test set, honestly, with failure cases shown.
- **Add-ons and stretch:** each one is scored the same way when it gets built (same metrics, held-out regions, honest comparison).
- **Size range stated up front:** detection is only claimed for craters ≥ ~10 px across (≈ 1 km at 100 m/px). Each phase states its size range in its results.

**Non-goals:** crater age or degradation classification, real-time inference, sub-kilometer craters, a production web service.

## Data

| Role | Dataset | Notes |
|---|---|---|
| Imagery (primary) | LROC WAC global mosaic, 100 m/px | Optical. Visually clear for figures, but lighting/shadows vary. |
| Imagery (later add-on) | LOLA DEM (SLDEM2015 within ±60°; LOLA polar DEMs beyond) | Elevation. Lighting-independent; what DeepMoon used. |
| Imagery (later add-on: poles) | LROC WAC polar stereographic mosaics | Optical, for latitudes beyond ±60°. |
| Labels / ground truth | Robbins (2018) lunar crater database | 1,296,796 craters (1–2,492 km), most complete above ~1–2 km. |
| Mars imagery (stretch) | THEMIS daytime IR global mosaic, 100 m/px | |
| Mars labels (stretch) | Robbins & Hynek (2012) Mars crater database | |

**Rules:**
- **Raw data never goes in git.** `scripts/download_data.py` fetches everything into `data/raw/` and verifies checksums. Derived tiles go in `data/processed/`.
- **Projections matter.** The global mosaics are equirectangular, so craters stretch east–west by 1/cos(lat) (2× at 60°). **Every tile, for every model, is reprojected to a local projection centered on that tile** (stereographic: it maps circles to exact circles; `geo/local.py`) before training or inference, so craters stay round and pixel scale is uniform. Detections are converted back to lat/lon through the same transform. This lives in one place: the tiling code.
- **Latitude limit:** Phases 1–2 stay within ±60°. The limit is about low sun angle and long shadows near the poles, not shape. The poles are a later add-on using polar stereographic mosaics plus LOLA elevation, which isn't affected by lighting.
- **Coordinates:** catalogs use planetocentric lat/lon in degrees, east-positive longitude in −180…180, and diameter in km. Convert Robbins' columns to this on load and nowhere else.
- **Split by region, never by random tile.** Train, validation and test are separate longitude bands (or held-out regions), so neighboring tiles can't leak between splits. The test regions are fixed once and never tuned on.
- **Robbins is imperfect ground truth.** It misses craters in some areas, so some "false positives" will be real craters. Spot-check and note this in the write-up instead of hiding it.

## Approach

**Pipeline (shared by every model):**

```
download → tile + reproject → make labels → train → predict per tile → merge tiles → catalog → evaluate
```

Only the model in the middle changes between phases. Tiling, labels, merging and evaluation are shared code, so the comparison is fair. Every model returns the same thing per tile: a list of `(x_px, y_px, radius_px, score)`.

**Tiling:**
- 512×512 px tiles with 50% overlap. Any crater up to 256 px (25.6 km) across then appears whole in at least one tile.
- **Phase 1 cap: single scale (100 m/px), craters 1–20 km only** (10–200 px). Training labels, predictions and evaluation all use this range. Robbins craters outside it are ignored, not counted as misses.
- **Phase 2+: multi-scale pyramid.** Craters go up to hundreds of km, so tiles are added at downsampled levels (2×, 4×, …). Each crater is labeled only at the level where it is ~10–200 px across. This lifts the 20 km cap. Phase 1 results are re-run on the pyramid so the comparison stays fair.
- Merge step: convert detections to lat/lon, then remove duplicates from overlaps and pyramid levels. Two detections are the same crater if the centers are within 0.5·D and the diameters are within ~25%. Keep the higher score.

**Phase 1: YOLO baseline**
- Ultralytics YOLO (current version), fine-tuned from pretrained weights. Grayscale is copied to 3 channels.
- Labels: square box around each Robbins crater.
- Box → circle: center = box center, diameter = mean of box width and height.

**Phase 2: U-Net + circle fitting**
- U-Net with a pretrained encoder (`segmentation_models_pytorch`), trained to predict **crater rims as thin rings** (DeepMoon-style targets drawn from Robbins).
- Loss: BCE + Dice, because rim pixels are rare.
- Circle extraction from the rim mask is built in stages. Each stage is scored before the next one starts:
  1. **Template matching** (as in DeepMoon). Main method; comparable to published results.
  2. **Least-squares refinement.** Re-fit each matched circle to nearby rim pixels for a sub-pixel radius. Measure the change in diameter error.
  3. **Hough transform** (OpenCV) as an alternative, for the write-up's comparison table.

**Later add-on: LOLA elevation fusion.** Add elevation (and/or hillshade) as an extra input channel to both models. Measure the gain over optical-only.

**Later add-on: Poles.** Tile from the polar stereographic mosaics and polar DEMs. Same pipeline, same local reprojection, same evaluation. Report how much elevation helps where the lighting is harsh.

**Stretch: Mars.** Run the trained Moon models on THEMIS tiles unchanged (zero-shot), then fine-tune on a small Mars training region. Report both.

## Evaluation

**Matching a detection to a Robbins crater:** three criteria, all computed by `evaluate.py` from the same detections.

| Criterion | Rule | Used for |
|---|---|---|
| **Strict (headline)** | center distance ≤ 0.25 · D_ref **and** \|D_det − D_ref\| / D_ref ≤ 0.25 | Main numbers everywhere. Close to how much human experts disagree with each other. |
| **IoU** | circle IoU ≥ 0.5; also mAP over IoU 0.5–0.95 | ML-standard column; comparable to YOLO crater papers. |
| **DeepMoon** | Δcenter² / r_min² < 1.8 **and** \|Δr\| / r_min < 1.0 | Only the DeepMoon comparison row, using their own rule. |

- One-to-one: each Robbins crater matches at most one detection, assigned greedily from the highest score down.
- The tile-merge (de-duplication) rule in Approach is separate and doesn't change with these.
- Only Robbins craters inside the phase's size range and the test region count. Detections just outside the range get a ±10% buffer, so a 20.5 km crater isn't counted as a false positive.

**Metrics (all reported on the held-out test regions):**
- Precision, recall, F1 at the chosen score threshold, plus a precision–recall curve and average precision (AP) across thresholds.
- **Recall by diameter bin** (1–2, 2–5, 5–10, 10–20 km; more bins once the pyramid lifts the cap). This shows where each model breaks down.
- **By terrain:** maria vs highlands. Crater density and appearance differ a lot between them.
- Median location error (as a fraction of D, and in km) and median relative diameter error, on matched craters.

**Rules:**
- **Thresholds are tuned on validation, never on test.** The test regions are used only for final numbers.
- **One script makes every number.** `evaluate.py` writes `results/<run_id>/metrics.json`, figures and a copy of the config. README tables are generated from these files, never typed by hand.
- **Every comparison uses identical test tiles, matching rules and size range.** If any of these change, every model gets re-scored.
- **Robbins gaps:** hand-check 100 false positives per model (procedure below). Report "adjusted precision" *next to* the raw precision, never instead of it.
- **External comparison:** DeepMoon's published results can be cited for context, with a clear caveat (DEM input vs optical, different size range and test region). It is not a head-to-head result.

**False-positive review (per model, ~1 hour of manual work):**
1. **Sample.** `scripts/sample_fps.py` picks 100 false positives (under the strict criterion) at random from the test regions, with a fixed seed. Each gets an ID and its size bin.
2. **Auto-flag first.** The script labels the cases that need no judgment:
   - *Duplicate:* another detection already matched the same Robbins crater.
   - *Near-miss:* a Robbins crater lies within 1·D but failed the thresholds (logs which one failed: position or size).
   Only the rest need a human look.
3. **Make chips.** For each one, save an image cut-out from the reprojected tile, centered on the detection and ~3× its diameter wide. Overlay the detection circle in one color and nearby Robbins craters in another. Hide the model score so it doesn't bias the call.
4. **Review.** Go through the chips in random order in a small notebook (ipywidgets, keys 1–5) that writes to `results/<run_id>/fp_review.csv` (`id, category, notes`). Categories:
   1. **Real crater missing from Robbins:** circular depression, a rim, and shading consistent with the sun direction (bright wall on one side, shadow on the other).
   2. **Near-miss** (confirm or override the auto-flag).
   3. **Non-crater:** shadow, ridge, hill, mosaic seam, overlapping rims read as one.
   4. **Duplicate** (confirm the auto-flag).
   5. **Uncertain:** counted separately and never folded into the other categories.
   For ambiguous ones, check the spot in LROC QuickMap (much higher resolution NAC imagery) before deciding.
5. **Report.** The share of each category with 95% confidence intervals (~±10% at n = 100). Adjusted precision = (TP + estimated real-crater FPs) / (TP + FP). A failure gallery with 3–4 chips per category for the write-up.
6. **Keep it.** `fp_review.csv` is small and committed to git, so the numbers can be reproduced and re-checked.

**Phase 2 results table** (filled as stages finish): YOLO · U-Net + template matching · + LSQ refinement · U-Net + Hough. Same metrics for each.

## Repo structure

```
lunar-crater-detection/
├── CLAUDE.md
├── README.md               # results-first: hero figure, metrics table, how to run
├── pyproject.toml
├── configs/                # one YAML per experiment (data, model, eval settings)
├── scripts/                # thin command-line entry points, no logic
│   ├── download_data.py
│   ├── make_tiles.py
│   ├── train.py
│   ├── predict.py          # region → crater catalog (CSV + GeoPackage)
│   ├── evaluate.py
│   └── sample_fps.py
├── src/craters/
│   ├── data/               # downloads, Robbins loading + column conversion
│   ├── geo/                # projections, local reprojection, pixel ↔ lat/lon
│   ├── tiling/             # tiles, pyramid levels, label generation (boxes, rim rings)
│   ├── models/
│   │   ├── yolo/
│   │   └── unet/           # model + circle fitting: template, lsq_refine, hough
│   ├── postprocess/        # merge tiles, de-duplicate
│   ├── eval/               # 3 matching criteria, metrics, plots
│   └── catalog.py          # write CSV / GeoPackage
├── notebooks/              # exploration + FP review only; import from src/
├── tests/
├── data/                   # gitignored: raw/, processed/
├── results/<run_id>/       # metrics.json, config copy, fp_review.csv, figures
└── docs/                   # write-ups and README figures
```

**Rules:**
- **Logic lives in `src/craters/`.** Scripts only parse arguments and call it, and notebooks only import it. Nothing important exists only in a notebook.
- **Each model plugs in the same way:** it implements `predict_tile(tile) → list[(x_px, y_px, radius_px, score)]`. Everything before and after is shared.
- **Every run is driven by a config file**, and gets a `run_id` (date + short name + git commit hash). The config is copied into its results folder.
- **Experiment tracking: Weights & Biases, off by default.** Config key `tracking: wandb | none`, so the repo runs without an account. W&B logs training: loss/metric curves, GPU use and a few sample prediction images per epoch. YOLO uses Ultralytics' built-in integration; U-Net logs with `wandb.log`. **`results/` stays the source of truth.** Final metrics come from `evaluate.py` files in git; W&B only gets a copy. The W&B project is public and linked from the README.
- **What's in git:** code, configs, `metrics.json`, `fp_review.csv` and small figures. **Not in git:** data, tiles, checkpoints, full catalogs. Final model weights and the final catalog are published as a GitHub Release (or on Hugging Face Hub) and linked from the README.
- **Tests cover the parts that fail silently:** coordinate conversion, reprojection round-trips (lat/lon → pixel → lat/lon), the matching criteria and tile merging. Model training isn't unit-tested.

## Environment & commands

**Setup:**
- Python 3.12, managed with **uv** (`pyproject.toml` + `uv.lock` committed).
- **No system GDAL.** Geospatial work goes through `rasterio`, `pyproj`, `geopandas` and `shapely`, whose pip wheels bundle GDAL/PROJ. This avoids the usual Windows GDAL install pain. Never add `osgeo`/`gdal` as a dependency.
- **Hardware:** three places to run, same scripts and configs everywhere:
  - **Desktop: RTX 3060 (12 GB) — main training machine.** Full training runs, including multi-hour and overnight ones. Starting points: YOLO small/medium at 512 px, batch ~16; U-Net with a ResNet34 encoder, batch ~16.
  - **Laptop: RTX 3050 Ti (4 GB) — development.** Writing code, debugging and quick runs on a small subset (`configs/*_debug.yaml`: a few hundred tiles, a few epochs). YOLO nano/small batch ~8; U-Net ResNet18/34 batch ~4. Laptop GPUs throttle, so no long runs here.
  - **Kaggle (Colab as backup) — overflow.** Extra runs in parallel with the desktop, e.g. the circle-fitting or ablation sweeps in Phase 2.
  - Always use mixed precision (AMP). On out-of-memory errors, lower the batch before shrinking tiles.
  - **Data location comes from the `CRATERS_DATA_DIR` environment variable**, never a path in code, since each machine stores data differently. Each machine runs `download_data.py` itself; checksums keep the copies identical.
- PyTorch is installed with CUDA support (the CUDA build from PyTorch's index, set in `pyproject.toml`).
- Main dependencies: `torch`, `ultralytics`, `segmentation-models-pytorch`, `rasterio`, `pyproj`, `geopandas`, `shapely`, `scikit-image`, `opencv-python`, `numpy`, `pandas`, `wandb`. Dev: `pytest`, `ruff`.
- Disk: the WAC mosaic is several GB, and tiles add more. Keep ~50 GB free.
- Dev machine is Windows: commands below work in PowerShell. Use `pathlib` for paths, never hard-coded `/` or `\`.

**Commands:**

```
uv sync                                                       # install / update env
uv run python scripts/download_data.py --datasets wac robbins # fetch + verify checksums
uv run python scripts/make_tiles.py --name phase1 --workers 8           # add --resume after an interruption
uv run python scripts/copy_tiles_fast.py --name phase1                 # optional: train+val tiles to the SSD (CRATERS_FAST_DIR)
uv run python scripts/train.py      --config configs/phase1_yolo.yaml      # add --tracking wandb to log to W&B
uv run python scripts/train.py      --resume results/<run_id>           # carry on an interrupted run
uv run python scripts/predict.py    --config configs/phase1_yolo.yaml --region <lon_min> <lon_max> <lat_min> <lat_max> --out catalog.gpkg
uv run python scripts/evaluate.py   --run results/<run_id>
uv run python scripts/sample_fps.py --run results/<run_id>
uv run pytest                                                 # tests
uv run ruff check . ; uv run ruff format .                    # lint + format
```

Run `pytest` and `ruff` before every commit.

## Conventions

**Units and names (most important):**
- Every variable, column and argument that carries a unit says so: `diameter_km`, `radius_px`, `lat_deg`, `lon_deg`, `dist_m`. Never bare `r`, `d`, `x`.
- **Diameter outside, radius inside.** Catalogs, metrics and figures use `diameter_km`. Model code and circle fitting use `radius_px`. Convert only at the catalog boundary (`catalog.py`).
- **Crater table schema** (pandas/geopandas, everywhere): `lat_deg, lon_deg, diameter_km, score, source`. Robbins is converted to this on load.

**Geospatial:**
- Lat/lon convention is in Data (planetocentric, east-positive, −180…180).
- Moon CRS comes from pyproj: `IAU_2015:30100` (sphere, R = 1737.4 km). Mars: `IAU_2015:49900`. Never hand-type radii or proj strings.
- Pixels: `(x, y) = (column, row)`, origin at the top-left corner of the top-left pixel. All pixel ↔ map conversion goes through rasterio/pyproj transforms. No hand-written geotransform math.

**Code:**
- `ruff` formats and lints. Type hints and a short docstring (with units) on every public function.
- **No magic numbers.** Thresholds (matching, merging, template matching, score cutoffs) live in config files.
- `logging`, not `print`, inside `src/`. Fail loudly: no bare `except`, no silently skipped tiles. Log and count anything dropped.
- Seeds are set from the config (Python, NumPy, PyTorch) so runs repeat.

**Figures:**
- One plotting helper in `src/craters/eval/` sets the style. Every figure is saved as PNG + SVG, except map figures with imagery: PNG only (an SVG just embeds the raster, ~9 MB for one WAC region).
- Colorblind-safe colors and units on every axis.
- **Map figures get a scale bar, north arrow and lat/lon gridlines.** Geospatial reviewers look for this.

**Git:**
- Small commits, ideally every working session. `main` always runs.
- Commit straight to `main` by default. **Branch only for risky work** (big refactors, experiments that may be thrown away), and merge when it works.
- Commit prefixes use a slash: `feat/`, `fix/`, `data/`, `exp/` (experiment/results), `docs/`, `test/`. Example: `feat/ add local reprojection to tiling`.

## Portfolio deliverables

**README (results first, code second):**
1. One-line pitch + **hero figure**: detected craters vs Robbins overlaid on a WAC region.
2. Headline metrics table, generated from `results/` (strict criterion; IoU and DeepMoon columns below it).
3. Pipeline diagram (download → tile → model → merge → catalog → evaluate).
4. Links: interactive map, write-ups, W&B dashboards, released catalog and weights.
5. "Run it yourself" in ≤ 3 commands.
6. **Limitations**, stated plainly (size range, latitude limit, Robbins gaps).

**After every phase, a "showable" checklist:**
- [ ] Metrics table + recall-by-size and PR-curve figures
- [ ] Failure gallery (from the FP review)
- [ ] Write-up in `docs/` (~1,000–1,500 words: problem → approach → results → failures → what's next), written so it can also go on the portfolio site as is
- [ ] README updated
- [ ] 1–2 resume bullets with real numbers

**Releases:**
- Final crater catalog (CSV + GeoPackage) as a GitHub Release, archived on **Zenodo for a citable DOI**.
- Model weights on **Hugging Face Hub** with a model card (data, metrics, limitations).

**Interactive map demo:**
- **First: static web map** on GitHub Pages. Detected craters vs Robbins (GeoJSON) over a WAC basemap, click a crater to see its diameter, score and match status. Cheap to host and always works.
- **Later: live demo** as a Hugging Face Space (Gradio). Pick a region, run the model, view the catalog.

**Short demo video/GIF (30–60 s):** pan across the map with detections, for the top of the README and the portfolio site.

**Portfolio site:** Sheil's personal site is still in progress (not live yet). Each phase write-up and the hero figures get a project page there once it launches. The README links to it.

**LinkedIn: one post near the end**, not per phase. Hero figure or demo GIF, headline numbers, links to the repo, map and write-up.

**Tone:** honest and specific. Real numbers, failure cases shown, no overclaiming ("detects craters 1–20 km within ±60°", not "detects all lunar craters").

## Working with me
- I'm learning and need to be able to explain every step. After each change, briefly explain what you did and why.
- Keep explanations simple and short; use a small diagram, table or figure when it helps
- For changes touching more than 3 files, outline a plan step by step first and wait for my OK
- Write plain, human-readable code with comments that explain *why*, not just *what*. Clear over clever.
- Small daily steps: each session ends with something that runs or gets scored
- Don't change my manual work unless I ask: `fp_review.csv` labels, write-up wording in `docs/`, test-region choices
- Never type or edit result numbers by hand; they come from `results/`
- **Keep the README's "Set up on a new machine" section current.** Any task that adds a setup step (env var, dependency with special install, dataset, CUDA, W&B login) updates it in the same task, as copy-paste PowerShell.
- **Keep `docs/references.md` current.** Every new paper, dataset or code source gets an entry in the same task, in the file's existing style ("Used for:" line, DOI/URL). Mark anything seen only through citations **(not read directly)**; never invent citation details. Add entries without rewording existing ones.
- Ask before every `git push`.

## Avoid (generic AI look)
- No buzzword copy in README or write-ups ("passionate", "leveraging", "seamless", "groundbreaking", "state-of-the-art", "testament to")
- No overclaiming: state the size range, latitude limit and test region with every number
- No emoji as bullets; no badge walls in the README beyond a few useful ones
- No boilerplate comments (`# import libraries`, `# define function`); comment the reasoning instead
- No needless abstraction: no class hierarchies or factories where a function does the job
- No rainbow/jet colormaps or 3D charts; use perceptually uniform colormaps (gray for imagery, viridis/cividis for values)
- The interactive map and project page should match the space theme of my portfolio site, not a default dashboard template

## Progress log
`PROGRESS.md` is the project's memory between chats.
- **Start of every session:** read the latest entries in `PROGRESS.md` before doing anything else.
- **End of every session:** add a dated entry at the top: what was done, decisions made (and why), what's broken or unfinished, and the next step.
- **Every entry that makes a choice gets a "Decisions and why (for explaining later)" section**, one bullet per decision: *the choice:* the reason, plus the alternative considered if there was one (e.g. "*Why stereographic (not orthographic):* ..."). Written so I can explain it in an interview without re-reading the code. Bugs caught get their own line with cause and fix.
- Keep the rest of the entry short. Link to commits, runs (`results/<run_id>`) or files instead of repeating them.
- If a decision changes something in this file, update this file too. `PROGRESS.md` records history; `CLAUDE.md` holds the current rules.

## Status & roadmap

**Current status:** Phase 1 in progress (1.5 done: YOLO debug runs work, W&B switch tested). Next task: 1.6. (Update this line whenever a task finishes.)

Each task is sized for about one session and ends with something that runs, a test that passes or a figure.

### Phase 0: Setup
- [x] 0.1 Repo: `uv init`, `pyproject.toml`, ruff, pytest, `.gitignore`, README stub. First commit.
- [x] 0.2 Config loader (YAML), logging helper, `CRATERS_DATA_DIR`. One test.
- [x] 0.3 Robbins: download, load, convert to the crater schema. Tests for the column conversion. Figure: crater size histogram.
- [x] 0.4 WAC mosaic: download with checksums, open with rasterio. **First figure: a WAC region with Robbins craters overlaid.**

### Phase 1: YOLO baseline (1–20 km, single scale)
- [x] 1.1 `geo/`: local reprojection of a tile, pixel ↔ lat/lon. Round-trip tests.
- [x] 1.2 `tiling/`: 512 px tiles at 50% overlap over a small region. Figure: tile grid on the map.
- [x] 1.3 Labels: Robbins → YOLO boxes per tile (1–20 km). Figure: boxes drawn on sample tiles to check them by eye.
- [x] 1.4 Choose train/val/test regions (longitude bands, maria and highlands in each). Write down why. Build the full tile set.
  - [x] 1.4a Mare map, split rule + `configs/splits.yaml`, splits figure (bands approved 2026-12-09, now fixed)
  - [x] 1.4b Parallel, resumable build of the full tile set + `dataset.yaml`
- [x] 1.5 YOLO debug run on the laptop (`phase1_yolo_debug.yaml`), W&B switch working.
- [ ] 1.6 Full YOLO training on the desktop.
- [ ] 1.7 `predict_tile` + merge/de-duplicate → catalog (CSV + GeoPackage). Figure: detections on a region.
- [ ] 1.8 `eval/` matching: strict, IoU, DeepMoon criteria. Tests with hand-made crater pairs.
- [ ] 1.9 `evaluate.py`: metrics JSON, PR curve, recall by size, maria vs highlands (needs a mare boundary map).
- [ ] 1.10 `sample_fps.py` + review notebook. Do the 100-FP review.
- [ ] 1.11 Phase 1 showable checklist: write-up, failure gallery, README with the hero figure.

### Phase 2: U-Net + circle fitting (all sizes)
- [ ] 2.1 Multi-scale pyramid tiling; lift the 20 km cap.
- [ ] 2.2 Re-run YOLO on the pyramid (new baseline).
- [ ] 2.3 Rim-ring targets from Robbins. Figure: rings drawn on tiles.
- [ ] 2.4 U-Net debug run (laptop), then full training (desktop/Kaggle).
- [ ] 2.5 Circle fitting stage 1: template matching. Score it.
- [ ] 2.6 Stage 2: least-squares refinement. Score it.
- [ ] 2.7 Stage 3: Hough. Score it.
- [ ] 2.8 FP review for U-Net. Comparison table (all models, all 3 criteria).
- [ ] 2.9 Phase 2 showable checklist + static interactive map (GitHub Pages).
- [ ] 2.10 Releases: catalog on GitHub + Zenodo DOI, weights on Hugging Face Hub.

### Later add-ons
- [ ] LOLA elevation fusion (optical vs optical + elevation)
- [ ] Polar regions beyond ±60°
- [ ] Live demo (Hugging Face Space)

### Stretch
- [ ] Moon → Mars (zero-shot, then fine-tuned)

### Wrap-up
- [ ] Demo GIF, portfolio-site project page, one LinkedIn post
