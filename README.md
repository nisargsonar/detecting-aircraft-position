# Detecting aircraft position from runway corners (LARD V2)

VIZA 669 (Intro to Deep Learning for VCIM, Texas A&M, Fall 2026) course project by Nisarg Sonar.

From a single camera frame of a landing approach, a neural network finds the runway's 4 corners; geometry (PnP)
then turns those 4 pixels into the aircraft's position, and from that the three numbers a pilot needs:
**distance to the threshold, lateral angle, glide angle**. Trained and tested on the synthetic
[LARD V2](https://huggingface.co/datasets/DEEL-AI/LARD_V2) dataset; test airports are never seen in training.

## Pipeline

```
camera image (1024²) → YOLO runway box → crop 1.6× the box, resize to 256²
   → backbone (ResNet-50 or DINOv2) → one 64×64 heatmap per corner → soft-argmax (sub-pixel corner)
   → PnP with the runway's real size → distance, lateral angle, glide angle
```

**The one change versus the released YOLOv8-Pose baseline:** YOLO reads the corners as numbers from the full
image, where the runway is often ~20 px. This project zooms into the runway first and predicts a heatmap per
corner, so a corner can land between pixels. The runway box and the geometry are the same for both.

![Demo: YOLO box, zoomed crop with true / YOLO / ours corners, heatmaps](demo/out/demo_near_0.png)

### Demo

![Demo: one command runs a test image through every model; the figure shows the YOLO box, the zoomed crop with true / YOLO / our corners, and our heatmaps; the table gives distance and angle errors](demo/pipeline_demo.gif)

`python3 demo/demo_one.py --pick near` on a test image from an airport never seen in training. Panel 1: YOLO's box
(the runway is ~33 × 29 px). Panel 2: zoomed crop, white = true corners, orange = YOLO, blue = ours. Panel 3: our
heatmaps, one bright spot per corner. Table: true distance 1,906 m; YOLO's corners give 155 m position error, ours 19 m.
Full-quality video: [`Recording of pipeline.mp4`](Recording%20of%20pipeline.mp4).

## Results (whole LARD V2 test split, test airports never seen in training, medians)

Final models: ResNet-50 and DINOv2 ViT-S/14, each trained for 6 epochs on the whole train split of ArcGIS, Bing,
Google Earth and X-Plane (46,283 crops). Microsoft Flight Simulator is held out as an unseen renderer. Every model,
YOLO included, is scored on the same runways with the same detector boxes.

**Four training renderers, n = 35,857 runways**

| Model | Corner error | ≤ 1 px | Position error | Lateral | Glide |
|---|---|---|---|---|---|
| YOLOv8-Pose (released by the LARD authors) | 1.42 px | 25% | 311 m | 0.14° | 0.21° |
| ResNet-50, Bing subset (4,599 crops) | 1.46 px | 23% | 351 m | 0.17° | 0.24° |
| Run A: ResNet-50, Bing + X-Plane (15,925 crops) | 1.23 px | 34% | 265 m | 0.13° | 0.19° |
| DINOv2, full data (46,283 crops) | 1.10 px | 43% | 253 m | 0.10° | 0.18° |
| **ResNet-50, full data (46,283 crops)** | **1.08 px** | **44%** | **239 m** | **0.11°** | **0.18°** |

Paired bootstrap (2,000 resamples, 95% CI):
- **Corners, full ResNet-50 vs YOLO:** −0.33 px (−0.34 to −0.33); closer on 75% of runways.
- **Position, full ResNet-50 vs YOLO:** −72 m (−78 to −67), significant. It is significant on each renderer on its own:
  Bing −56 m, X-Plane −102 m, ArcGIS −78 m, Google Earth −29 m.
- **More data helps:** 4,599 → 15,925 → 46,283 crops gives 351 → 265 → 239 m (full vs Bing subset: −112 m, −118 to −106).
- **CNN vs ViT:** on the training renderers ResNet-50 is slightly better (−14 m, −18 to −9). On **Flight Simulator**
  (n = 11,334, never trained on) DINOv2 is better: 227 vs 263 m (−36 m, −46 to −26) and 1.29 vs 1.40 px.

Earlier experiments (Bing test, 1,086 runways):
- **Two runways in view** (joint PnP on all 8 corners, n = 92 images): 421 m → 46 m. The wrong-runway check
  picks the lined-up runway correctly in 95.7–96.7% of these images.
- **Edge keypoints** (16-point PnP): no gain, +2 m (−15 to +25, n = 1,080).

**What fails, and why:**
- **Distance, not direction:** 237 m of the 239 m median position error lies along the runway. Lateral and glide
  errors are 0.11° and 0.18°.
- **Tiny far runways:** a ~1 px shift changes the runway's apparent length, which PnP reads as distance. Even the
  true labels (whole pixels) give 206 m beyond 4.5 km vs 17 m under 2.5 km.
- **Look-alike pavement:** rare gross misses where the network locks onto nearby paving; 5.4% of runways have
  more than 3 px corner error, vs 10.9% for YOLO.
- **New renderer:** every model gets worse on Flight Simulator's rendering style (corner error 1.08 → 1.40 px for ResNet-50);
  the ViT loses less.

Full-data numbers per renderer, with n and CIs: [`results/FULL_RESULTS.md`](results/FULL_RESULTS.md) (`results/full_results.json`).
Earlier experiments: [`results/MORNING_REPORT.md`](results/MORNING_REPORT.md) and `results/results.json`.
Failure examples: [`report/figs/fig5_failure_cases.png`](report/figs/fig5_failure_cases.png).

## Layout
| Path | What it is |
|---|---|
| `lard_geom.py` | Geometry: runway databases, label loader, IPPE PnP with physical constraints, guidance angles and errors |
| `corners/` | The corner model: `data.py` (crops, augmentation, 16-keypoint labels), `model.py` (ResNet-50 / DINOv2 + heatmap head, soft-argmax), `train.py`, `evaluate2.py`, `summarize.py`, `full_summary.py`, `val_breakdown.py` |
| `baselines/eval_yolov8pose.py` | Scores the released YOLOv8-Pose predictions on the full test set (n = 47,191 runways: 1.38 px, 308 m) |
| `improvements/multirunway2.py` | Joint two-runway PnP and the wrong-runway check |
| `demo/` | `demo_one.py` (one test image through every model, prints distance/angles, saves a figure), `show_label.py` |
| `data/` | Download scripts and the airport-level train/val/test splits |
| `runs/` | Training histories, logs and per-runway evaluation CSVs for every model |
| `results/` | `results.json`, `MORNING_REPORT.md`, multi-runway results |
| `report/` | Figure scripts, figures, and a results web page |

## Not included in this repository
- **Dataset images and metadata:** download LARD V2 from [Hugging Face](https://huggingface.co/datasets/DEEL-AI/LARD_V2).
  The per-renderer metadata CSVs go in `data/` as `m_<renderer>_<split>.csv`; `data/download_subset.py` and
  `data/download_more.py` fetch the images used here.
- **Runway databases:** clone [deel-ai/LARD](https://github.com/deel-ai/LARD) next to this folder (`../LARD/data/runways_db_V2_*.json`).
- **YOLOv8-Pose predictions:** `yolov8pose_IN_ODD_predictions.json` from
  [deel-ai-papers/Yolo_models_LARD_V2](https://github.com/deel-ai-papers/Yolo_models_LARD_V2) (AGPL-3.0), placed in `baselines/`.
- **Trained checkpoints** (93–389 MB each, over GitHub's file limit).

## Run
```bash
python3 data/download_subset.py && python3 data/download_more.py
python3 baselines/eval_yolov8pose.py
python3 -m corners.train --epochs 10                                         # ResNet-50, Bing subset
python3 -m corners.train --backbone dinov2_vits14 --out dinov2_bing --epochs 10
python3 -m corners.train --n-kp 16 --data bing_xplane --out runA --epochs 10  # Run A
python3 data/download_full.py                                                # whole train/test split
python3 -m corners.train --data full4 --out full_resnet50 --epochs 6          # final models
python3 -m corners.train --data full4 --backbone dinov2_vits14 --out full_dinov2 --epochs 6
python3 -m corners.evaluate2 --run full_resnet50 --test full_bing            # also full_xplane/arcgis/ges/flsim
python3 -m corners.evaluate2 --run runA --test bing_all                      # also: --test flsim, bing662
python3 improvements/multirunway2.py --run runA --test bing_all
python3 -m corners.summarize && python3 report/morning_report.py && python3 -m corners.full_summary
python3 demo/demo_one.py --pick near                                         # needs the checkpoints
```
Trained on an Apple M4 laptop (PyTorch, MPS): ~4–5 min per epoch for 4,599 crops, ~14 min for Run A's 15,925, ~43 min (ResNet-50) / ~45 min (DINOv2) for the full 46,283.

**DINOv2 on Python 3.9:** the `facebookresearch/dinov2` hub code uses `float | None` annotations (Python ≥ 3.10).
Here the cached copy in `~/.cache/torch/hub/facebookresearch_dinov2_main` was patched with
`from __future__ import annotations` (annotation-only change). Python ≥ 3.10 needs no patch.

## Dataset quirks handled in `lard_geom.load_labels`
- Runway names must be read as strings (`05`, not `5`), or ~7% of labels miss the runway database.
- The Google Earth and X-Plane CSVs have no `lat/lon/alt`. All renderers share the same scenario poses, so those
  are filled from the ArcGIS / Bing / Flight Simulator CSVs.
- ~7% of test labels reference runways absent from that renderer's runway database; they are skipped.

## Notes
- Training crops use the true box with random jitter as a detector stand-in; test crops use the released
  detector's boxes, so every model, YOLO included, starts from identical detections.
- The released YOLO training config uses the LARD test images as its validation set, so its numbers may be
  slightly optimistic. This project's validation set is 10 held-out training airports.
- LARD V2 is synthetic and daytime only; real flight footage has not been tested.
