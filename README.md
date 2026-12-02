# Detecting aircraft position from runway corners (LARD V2)

VIZA 669 (Intro to Deep Learning for VCIM, Texas A&M, Fall 2026) course project by Nisarg Sonar.

From a single camera frame of a landing approach, a neural network finds the runway's 4 corners; geometry (PnP)
then turns those 4 pixels into the aircraft's position, and from that the three numbers a pilot needs:
**distance to the threshold, lateral angle, glide angle**. Trained and tested on the synthetic
[LARD V2](https://huggingface.co/datasets/DEEL-AI/LARD_V2) dataset; test airports are never seen in training.

**Final submission:** report [`report/final/report.pdf`](report/final/report.pdf) · results video
[`demo/results_demo.mp4`](demo/results_demo.mp4) · trained models: [Google Drive](https://drive.google.com/drive/folders/1rTWWIUEUUxqap6H93_AsTgujQMhEOKuC?usp=sharing)

## Pipeline

```
camera image (1024²) → YOLO runway box → crop 1.6× the box, resize to 256²
   → backbone (ResNet-50 or DINOv2) → one 64×64 heatmap per corner → soft-argmax (sub-pixel corner)
   → PnP with the runway's real size → distance, lateral angle, glide angle
```

**The one change versus the released YOLOv8-Pose baseline:** YOLO reads the corners as numbers from the full
image, where the runway is often ~20 px. This project zooms into the runway first and predicts a heatmap per
corner, so a corner can land between pixels. The runway box and the geometry are the same for both.

![Demo: YOLO box, zoomed crop with true / YOLO / our corners, heatmaps](demo/out/demo_near_0.png)

`python3 demo/demo_one.py --pick near` with the final models, on a Bing Maps test image from an airport never seen in
training (KSTL 12L, 0.8 km out). Panel 1: YOLO's box (46 × 65 px). Panel 2: zoomed crop, white = true corners,
orange = YOLO, blue = ours. Panel 3: our heatmaps, one bright spot per corner. Position error: YOLO 92 m,
our ResNet-50 29 m, our DINOv2 4 m.

### Demo

![Demo: one command runs a test image through every model; the figure shows the YOLO box, the zoomed crop with true / YOLO / our corners, and our heatmaps; the table gives distance and angle errors](demo/pipeline_demo.gif)

Screen recording of the same demo with an earlier model (Run A) on another test image (KPBI 14): true distance 1,906 m;
YOLO's corners give 155 m position error, ours 19 m. Full quality: [`Recording of pipeline.mp4`](Recording%20of%20pipeline.mp4).
Results video (final models, ~70 s): [`demo/results_demo.mp4`](demo/results_demo.mp4).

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
| `corners/` | The corner model: `data.py` (crops, augmentation, 16-keypoint labels), `model.py` (ResNet-50 / DINOv2 + heatmap head, soft-argmax), `train.py`, `evaluate2.py`, `full_summary.py`, `full_extra.py`, `summarize.py`, `val_breakdown.py` |
| `baselines/eval_yolov8pose.py` | Scores the released YOLOv8-Pose predictions on the full test set (n = 47,191 runways: 1.38 px, 308 m) |
| `improvements/multirunway2.py` | Joint two-runway PnP and the wrong-runway check |
| `demo/` | `demo_one.py` (one test image through the models, prints distance/angles, saves a figure), `make_results_video.py`, `results_demo.mp4`, `show_label.py` |
| `data/` | `get_metadata.py`, image download scripts, airport-level splits (`split_full.json`) |
| `runs/` | Training histories, logs and per-runway evaluation CSVs for every model |
| `results/` | `results.json`, `MORNING_REPORT.md`, multi-runway results |
| `report/` | `final/report.pdf` (final report) and its HTML source and figures; `final_charts.py`, `final_images.py` (figure scripts); earlier figures and web page |

## Setup

Python 3.9+ (tested with 3.9.6 on an Apple M4 laptop, PyTorch MPS; CUDA or CPU also work).

```bash
git clone https://github.com/nisargsonar/detecting-aircraft-position.git && cd detecting-aircraft-position
pip install -r requirements.txt
python3 data/get_metadata.py                                  # LARD V2 label CSVs (~42 MB) -> data/m_*.csv
git clone -b LARD_V2 https://github.com/deel-ai/LARD ../LARD   # runway databases: ../LARD/data/runways_db_V2_*.json
curl -L -o baselines/yolov8pose_IN_ODD_predictions.json \
  https://github.com/deel-ai-papers/Yolo_models_LARD_V2/raw/main/yolo_v8_models/yolov8pose_IN_ODD_predictions.json
```
The YOLOv8-Pose predictions are the LARD authors' released detector output (AGPL-3.0). Every model here uses its boxes.

**Trained models** (too large for GitHub): [Google Drive folder](https://drive.google.com/drive/folders/1rTWWIUEUUxqap6H93_AsTgujQMhEOKuC?usp=sharing). Download the folders
`full_resnet50/` and `full_dinov2/` into `runs/`, so the demo finds `runs/full_resnet50/best.pt` (ResNet-50, 130 MB) and
`runs/full_dinov2/best.pt` (DINOv2 ViT-S/14, 93 MB). Only `best.pt` is needed to run the models; `last.pt` is the
resumable training state (weights + optimizer), and `history.json` has the per-epoch losses.
DINOv2's architecture code is fetched once from `torch.hub` (`facebookresearch/dinov2`).

## Run

**Quick demo** (needs only the setup above; the one test image is downloaded automatically):
```bash
python3 demo/demo_one.py --pick near        # also: mid, far, random;  --seed N picks another runway
```
It prints true vs predicted distance, lateral angle and glide angle for YOLOv8-Pose, ResNet-50 and DINOv2, and saves
a figure to `demo/out/`.

**Reproduce the results** (downloads ~97k images, ~3 h; training ~4.5 h per model on a laptop GPU):
```bash
python3 data/download_full.py                                                 # whole train/val/test split
python3 baselines/eval_yolov8pose.py                                          # YOLOv8-Pose on the full test set
python3 -m corners.train --data full4 --out full_resnet50 --epochs 6          # ResNet-50
python3 -m corners.train --data full4 --backbone dinov2_vits14 --out full_dinov2 --epochs 6
for t in full_bing full_xplane full_arcgis full_ges full_flsim; do
  python3 -m corners.evaluate2 --run full_resnet50 --test $t                 # per-runway CSVs in runs/<run>/
  python3 -m corners.evaluate2 --run full_dinov2 --test $t
  python3 improvements/multirunway2.py --run full_resnet50 --test $t          # two runways + wrong-runway check
done
python3 -m corners.full_summary && python3 -m corners.full_extra              # results/FULL_RESULTS.md, *.json
python3 report/final_charts.py && python3 report/final_images.py               # report figures
python3 demo/make_results_video.py                                            # results video
```
Training checkpoints every epoch and resumes from `runs/<run>/last.pt` if interrupted. Earlier, smaller experiments
(Bing subset, Run A, 16 edge keypoints) use `data/download_subset.py`, `data/download_more.py`,
`--data bing_subset|bing_xplane` and `--n-kp 16`; their results are in `results/MORNING_REPORT.md`.

**DINOv2 on Python 3.9:** the `facebookresearch/dinov2` hub code uses `float | None` annotations (Python >= 3.10).
On Python 3.9, `corners/model.py` adds `from __future__ import annotations` to the downloaded hub code automatically
(annotation-only change) and loads it again. Python >= 3.10 needs nothing.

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
