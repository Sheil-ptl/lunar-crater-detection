# References

Sources behind the project's data choices and evaluation rules, grouped by what they support.
Entries marked **(not read directly)** were found only through citations in other papers. Read them before citing them in a write-up.

## Ground truth

- **Robbins, S. J. (2019).** A new global database of lunar impact craters >1–2 km: 1. Crater locations and sizes, comparisons with published databases, and global analysis. *Journal of Geophysical Research: Planets.* <https://doi.org/10.1029/2018JE005592>
  - Used for: all lunar labels and evaluation. Usually cited as "Robbins 2018" (the database year); the paper came out in 2019.
- **Data: Robbins (2018) lunar crater database**, USGS Astrogeology Science Center (PDS4 bundle `lunar_crater_database_robbins_2018_bundle`). <https://astrogeology.usgs.gov/search/map/moon_crater_database_v1_robbins>
  - Used for: the label file itself. 96 MB zip, 1,296,796 craters. Downloaded 2026-12-08; SHA-256 recorded in `src/craters/data/download.py`. Column meanings (planetocentric lat, positive-east lon 0–360) come from the PDS label inside the zip.

## Imagery

- **Speyerer, E. J., Robinson, M. S., Denevi, B. W., & LROC Science Team (2011).** Lunar Reconnaissance Orbiter Camera global morphological map of the Moon. *42nd Lunar and Planetary Science Conference*, abstract 2387. <https://www.lpi.usra.edu/meetings/lpsc2011/pdf/2387.pdf>
  - Used for: citing the WAC mosaic (USGS asks users to cite this).
- **Data: Moon LRO LROC WAC Global Morphology Mosaic 100m (June 2013)**, LROC Team / Arizona State University, published by USGS Astrogeology. <https://astrogeology.usgs.gov/search/map/moon_lro_lroc_wac_global_morphology_mosaic_100m>
  - Used for: all Phase 1–2 imagery. 6.0 GB GeoTIFF, 109,164 × 54,582 px, equirectangular on the 1,737.4 km sphere. Downloaded 2026-12-08; SHA-256 recorded in `src/craters/data/download.py`.
  - Built from images taken at solar incidence angles of roughly 55–75° (low sun, long shadows). Worth mentioning when discussing shadow-related false positives.

## Terrain (maria vs highlands)

- **Nelson, D. M., Koeber, S. D., Daud, K., Robinson, M. S., Watters, T. R., Banks, M. E., & Williams, N. R. (2014).** Mapping lunar maria extents and lobate scarps using LROC image products. *45th Lunar and Planetary Science Conference*, abstract 2861. **(not read directly)**
  - Used for: citing the mare boundary map (the citation its README asks for).
- **Data: Global Mapping of Lunar Mare Boundaries (65N and 65S)**, LROC Team / Arizona State University, LROC RDR product `SHAPEFILE_LROC_GLOBAL_MARE`. <https://data.lroc.im-ldi.com/lroc/view_rdr/SHAPEFILE_LROC_GLOBAL_MARE>
  - Used for: checking each train/val/test split has maria (`configs/splits.yaml`), and later the maria vs highlands scores. File `LROC_GLOBAL_MARE_180.ZIP` (8.75 MB, lon −180…180, 1,737.4 km sphere), downloaded 2026-12-09; SHA-256 recorded in `src/craters/data/download.py`. Digitised on the WAC 643 nm mosaic, a WAC band-ratio mosaic and a Clementine colour ratio at 1:200,000–1:500,000. 644 polygons, 7 invalid (repaired on load). The README writes the fields as `MARE_NAME, PERIMTR_KM, AREA_KM`; the file actually has `Perimtr_km, Area_km`.

## Projections and reprojection

- **Snyder, J. P. (1987).** Map Projections: A Working Manual. *U.S. Geological Survey Professional Paper 1395.* <https://doi.org/10.3133/pp1395> **(not read directly)**
  - Used for: the stereographic projection's properties behind the per-tile local map (conformal, maps circles on the sphere to circles, scale factor 2 / (1 + cos c) at angular distance c from the centre).
- **GDAL warp options (`XSCALE`, `YSCALE`)**, GDAL documentation, `GDALWarpOptions::papszWarpOptions`. <https://gdal.org/en/stable/api/gdalwarp_cpp.html>
  - Used for: fixing the resampling scale in `reproject_tile` (`src/craters/geo/local.py`). Without it GDAL estimates the scale from the source window, which spans the whole mosaic for tiles crossing lon ±180° and blurs them.

## Training labels

- **Ultralytics YOLO detection dataset format**, Ultralytics documentation. <https://docs.ultralytics.com/datasets/detect/>
  - Used for: the label files written by `make_tiles.py` (`src/craters/tiling/labels.py`): one `.txt` per image, one line per object, `class x_centre y_centre width height` as fractions of the image size; an empty file means no objects.

## Training

- **Ultralytics YOLO (YOLO26), version 8.4**, Ultralytics. Code: <https://github.com/ultralytics/ultralytics>, docs: <https://docs.ultralytics.com/>
  - Used for: the Phase 1 detector (`src/craters/models/yolo/train.py`), fine-tuned from Ultralytics' COCO-pretrained `yolo26n.pt` / `yolo26s.pt` weights (downloaded from the repository's GitHub releases). Training settings and their defaults: <https://docs.ultralytics.com/modes/train/>
- **PyTorch**, with CUDA wheels from <https://download.pytorch.org/whl/cu132>. <https://pytorch.org/>
  - Used for: training (through Ultralytics) on the GPU.
- **Weights & Biases.** <https://wandb.ai/>
  - Used for: optional training-curve logging (`tracking: wandb` in a config), through Ultralytics' built-in integration.

## Matching criteria (Evaluation section of CLAUDE.md)

### DeepMoon criterion: `Δcenter² / r_min² < 1.8` and `|Δr| / r_min < 1.0`

- **Silburt, A., et al. (2019).** Lunar crater identification via deep learning. *Icarus.* arXiv: <https://arxiv.org/abs/1803.02192>
  - Used for: the DeepMoon comparison row, and the U-Net rim-ring + template-matching approach in Phase 2.
- **DeepMoon code:** [`utils/template_match_target.py`](https://github.com/silburt/DeepMoon/blob/master/utils/template_match_target.py)
  - Where the exact thresholds are set: `longlat_thresh2 = 1.8`, `rad_thresh = 1.0`. Distances are normalized by the smaller of the two radii.

### Strict criterion: center ≤ 0.25·D and size within 25%

- **Automated crater detection on Mars using deep learning (2019).** arXiv: <https://arxiv.org/abs/1904.07991>
  - Matches within 0.25 diameter units in both position and size. Says this is close to how much human experts disagree with each other.
- **Automated crater detection with human level performance (2020).** arXiv: <https://arxiv.org/abs/2010.12520>
  - Uses a 25% diameter tolerance when matching to a catalog.
- **Robbins, S. J., et al. (2014).** The variability of crater identification among expert and community crater analysts. *Icarus.* **(not read directly)**
  - Cited by the papers above as the source for how much human crater counts vary.

### IoU criterion: circle IoU ≥ 0.5, plus mAP over IoU 0.5–0.95

- **YOLO-SCNet: A framework for enhanced detection of small lunar craters (2025).** *Remote Sensing.* <https://doi.org/10.3390/rs17111959>
- **YOLOLens: A deep learning model based on super-resolution to enhance the crater detection of the planetary surfaces (2023).** *Remote Sensing.* <https://www.mdpi.com/2072-4292/15/5/1171>
- **Crater-MASN: A multi-scale adaptive semantic network for efficient crater detection (2025).** *Remote Sensing.* <https://doi.org/10.3390/rs17183139>
  - Uses Robbins as ground truth with one-to-one matching at IoU ≥ 0.5.
- **AI-enabled crater-based navigation for lunar mapping (2025).** arXiv: <https://arxiv.org/abs/2509.20748>
  - Mask R-CNN, matched against the full Robbins database at IoU > 0.5.
- mAP over IoU 0.5–0.95 is the standard COCO object-detection metric. No single crater paper is needed for it.
