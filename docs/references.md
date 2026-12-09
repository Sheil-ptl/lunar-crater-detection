# References

Sources behind the project's data choices and evaluation rules, grouped by what they support.
Entries marked **(not read directly)** were found only through citations in other papers. Read them before citing them in a write-up.

## Ground truth

- **Robbins, S. J. (2019).** A new global database of lunar impact craters >1–2 km: 1. Crater locations and sizes, comparisons with published databases, and global analysis. *Journal of Geophysical Research: Planets.* <https://doi.org/10.1029/2018JE005592>
  - Used for: all lunar labels and evaluation. Usually cited as "Robbins 2018" (the database year); the paper came out in 2019.
- **Data: Robbins (2018) lunar crater database**, USGS Astrogeology Science Center (PDS4 bundle `lunar_crater_database_robbins_2018_bundle`). <https://astrogeology.usgs.gov/search/map/moon_crater_database_v1_robbins>
  - Used for: the label file itself. 96 MB zip, 1,296,796 craters. Downloaded 2026-12-08; SHA-256 recorded in `src/craters/data/download.py`. Column meanings (planetocentric lat, positive-east lon 0–360) come from the PDS label inside the zip.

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
