# Full-dataset results (whole LARD V2 test split)

- Test = whole LARD V2 test split, IN_ODD runways with a detector box (IoU>=0.3, score>=0.25); test airports never seen in training.
- Full-data models trained on ArcGIS + Bing + Google Earth + X-Plane train splits (val = 10 held-out airports), 6 epochs each. Flight Simulator was never used for training: it is the unseen-renderer test, so YOLO is not compared there.
- Run A saw Bing + X-Plane only; the two subset models saw Bing only. Run A predicts 16 keypoints; its pos4 uses the 4 corners.
- Released YOLO training config uses the LARD test split as its validation set, so YOLO numbers may be slightly optimistic.
- Training interruptions (Mac slept on low battery) paused but did not change training; runs resumed from saved state.

## Bing Maps

| Model | n | Corner px | ≤1 px | >1 km pos | Position m | Lateral ° | Glide ° | near / mid / far pos m |
|---|---|---|---|---|---|---|---|---|
| YOLOv8-Pose (released) | 6,619 | 1.37 | 25.0% | 14.8% | 324.9 | 0.151 | 0.216 | 97.6 / 391.4 / 579.0 |
| ResNet-50, full data (46,283 crops, 4 renderers) | 6,619 | 1.01 | 48.8% | 10.9% | 268.6 | 0.117 | 0.202 | 73.3 / 320.7 / 518.5 |
| DINOv2 ViT-S/14, full data (46,283 crops, 4 renderers) | 6,619 | 1.04 | 46.4% | 12.7% | 297.6 | 0.117 | 0.208 | 78.3 / 351.4 / 584.8 |
| Run A: ResNet-50, Bing + X-Plane (15,925 crops) | 6,619 | 1.07 | 43.9% | 11.0% | 283.3 | 0.127 | 0.215 | 77.8 / 332.2 / 539.3 |
| ResNet-50, Bing subset (4,599 crops) | 6,619 | 1.13 | 38.1% | 12.3% | 311.9 | 0.142 | 0.23 | 99.1 / 349.5 / 567.3 |
| DINOv2, Bing subset (4,599 crops) | 6,619 | 1.14 | 39.1% | 14.5% | 320.3 | 0.132 | 0.232 | 92.6 / 373.4 / 650.4 |

Paired differences (first minus second; negative = first is better), median, 95% CI:

- full_resnet50 vs yolo_corner_px: -0.36 px (-0.38 to -0.34), better on 77.7%, n = 6,619
- full_resnet50 vs yolo_pos_m: -56.29 m (-70.65 to -41.57), better on 57.5%, n = 6,619
- full_dinov2 vs yolo_corner_px: -0.33 px (-0.35 to -0.31), better on 76.9%, n = 6,619
- full_dinov2 vs yolo_pos_m: -27.28 m (-41.89 to -11.76), better on 54.2%, n = 6,619
- full_resnet50 vs full_dinov2_pos_m: -29.01 m (-41.59 to -17.07), better on 55.6%, n = 6,619
- full_resnet50 vs full_dinov2_corner_px: -0.03 px (-0.04 to -0.02), better on 53.1%, n = 6,619
- full_resnet50 vs resnet50_bing_pos_m: -43.36 m (-54.7 to -31.68), better on 57.6%, n = 6,619
- full_resnet50 vs runA_pos_m: -14.7 m (-25.44 to -3.89), better on 52.8%, n = 6,619
- full_dinov2 vs dinov2_bing_pos_m: -22.71 m (-35.22 to -11.23), better on 57.4%, n = 6,619

Full-data ResNet-50: >3 px corner error 5.1% (YOLO 9.0%); median distance error 265.2 m; true-corner floor 82.7 m (near <2.5 km: 16.5 / mid 2.5-4.5 km: 94.9 / far >4.5 km: 206.2).

## X-Plane

| Model | n | Corner px | ≤1 px | >1 km pos | Position m | Lateral ° | Glide ° | near / mid / far pos m |
|---|---|---|---|---|---|---|---|---|
| YOLOv8-Pose (released) | 11,299 | 1.69 | 19.3% | 12.9% | 294.8 | 0.124 | 0.187 | 77.4 / 336.8 / 559.6 |
| ResNet-50, full data (46,283 crops, 4 renderers) | 11,299 | 1.37 | 30.0% | 6.2% | 192.7 | 0.093 | 0.134 | 47.1 / 227.9 / 425.9 |
| DINOv2 ViT-S/14, full data (46,283 crops, 4 renderers) | 11,299 | 1.37 | 30.4% | 4.9% | 199.4 | 0.092 | 0.131 | 51.9 / 223.0 / 434.4 |
| Run A: ResNet-50, Bing + X-Plane (15,925 crops) | 11,299 | 1.41 | 28.7% | 6.1% | 199.2 | 0.104 | 0.135 | 46.2 / 229.7 / 428.7 |
| ResNet-50, Bing subset (4,599 crops) | 11,299 | 1.9 | 8.1% | 18.6% | 384.9 | 0.196 | 0.245 | 109.9 / 440.7 / 718.2 |
| DINOv2, Bing subset (4,599 crops) | 11,299 | 1.79 | 11.2% | 18.5% | 372.3 | 0.151 | 0.265 | 100.2 / 439.3 / 745.5 |

Paired differences (first minus second; negative = first is better), median, 95% CI:

- full_resnet50 vs yolo_corner_px: -0.32 px (-0.34 to -0.3), better on 71.9%, n = 11,299
- full_resnet50 vs yolo_pos_m: -102.14 m (-112.93 to -91.91), better on 63.9%, n = 11,299
- full_dinov2 vs yolo_corner_px: -0.33 px (-0.35 to -0.31), better on 73.1%, n = 11,299
- full_dinov2 vs yolo_pos_m: -95.37 m (-106.02 to -84.89), better on 61.8%, n = 11,299
- full_resnet50 vs full_dinov2_pos_m: -6.77 m (-14.03 to -0.39), better on 50.2%, n = 11,299
- full_resnet50 vs full_dinov2_corner_px: +0 px (-0.01 to 0.02), better on 52.1%, n = 11,299
- full_resnet50 vs resnet50_bing_pos_m: -192.25 m (-202.74 to -181.79), better on 71.6%, n = 11,299
- full_resnet50 vs runA_pos_m: -6.49 m (-12.43 to -0.55), better on 50.2%, n = 11,299
- full_dinov2 vs dinov2_bing_pos_m: -172.83 m (-184.95 to -161.03), better on 69.8%, n = 11,299

Full-data ResNet-50: >3 px corner error 6.7% (YOLO 15.8%); median distance error 191.3 m; true-corner floor 84.0 m (near <2.5 km: 17.4 / mid 2.5-4.5 km: 99.3 / far >4.5 km: 214.5).

## ArcGIS

| Model | n | Corner px | ≤1 px | >1 km pos | Position m | Lateral ° | Glide ° | near / mid / far pos m |
|---|---|---|---|---|---|---|---|---|
| YOLOv8-Pose (released) | 8,368 | 1.32 | 27.2% | 15.1% | 323.7 | 0.147 | 0.214 | 99.1 / 373.8 / 609.2 |
| ResNet-50, full data (46,283 crops, 4 renderers) | 8,368 | 0.99 | 50.7% | 10.8% | 246.2 | 0.116 | 0.194 | 68.8 / 305.7 / 473.2 |
| DINOv2 ViT-S/14, full data (46,283 crops, 4 renderers) | 8,368 | 1.0 | 49.8% | 11.6% | 270.0 | 0.109 | 0.198 | 75.4 / 323.6 / 526.0 |
| Run A: ResNet-50, Bing + X-Plane (15,925 crops) | 8,368 | 1.06 | 44.4% | 11.1% | 284.0 | 0.131 | 0.215 | 82.2 / 324.1 / 546.0 |
| ResNet-50, Bing subset (4,599 crops) | 8,368 | 1.13 | 38.8% | 13.0% | 311.3 | 0.145 | 0.232 | 97.6 / 355.1 / 575.7 |
| DINOv2, Bing subset (4,599 crops) | 8,368 | 1.1 | 41.9% | 13.7% | 291.2 | 0.125 | 0.217 | 82.1 / 352.7 / 588.5 |

Paired differences (first minus second; negative = first is better), median, 95% CI:

- full_resnet50 vs yolo_corner_px: -0.33 px (-0.34 to -0.32), better on 76.1%, n = 8,368
- full_resnet50 vs yolo_pos_m: -77.53 m (-89.21 to -65.41), better on 59.1%, n = 8,368
- full_dinov2 vs yolo_corner_px: -0.32 px (-0.33 to -0.31), better on 76.1%, n = 8,368
- full_dinov2 vs yolo_pos_m: -53.67 m (-66.16 to -42.58), better on 57%, n = 8,368
- full_resnet50 vs full_dinov2_pos_m: -23.85 m (-33.81 to -13.17), better on 53.4%, n = 8,368
- full_resnet50 vs full_dinov2_corner_px: -0.01 px (-0.02 to 0), better on 49.4%, n = 8,368
- full_resnet50 vs resnet50_bing_pos_m: -65.13 m (-73.9 to -53.49), better on 58.5%, n = 8,368
- full_resnet50 vs runA_pos_m: -37.8 m (-46.88 to -27.21), better on 55.4%, n = 8,368
- full_dinov2 vs dinov2_bing_pos_m: -21.24 m (-30.77 to -10.69), better on 56.4%, n = 8,368

Full-data ResNet-50: >3 px corner error 4.9% (YOLO 7.9%); median distance error 244.1 m; true-corner floor 84.0 m (near <2.5 km: 17.6 / mid 2.5-4.5 km: 100.5 / far >4.5 km: 203.3).

## Google Earth

| Model | n | Corner px | ≤1 px | >1 km pos | Position m | Lateral ° | Glide ° | near / mid / far pos m |
|---|---|---|---|---|---|---|---|---|
| YOLOv8-Pose (released) | 9,571 | 1.28 | 29.3% | 12.7% | 314.0 | 0.14 | 0.22 | 97.3 / 365.6 / 548.5 |
| ResNet-50, full data (46,283 crops, 4 renderers) | 9,571 | 1.0 | 50.1% | 9.1% | 285.0 | 0.118 | 0.203 | 70.9 / 328.3 / 558.3 |
| DINOv2 ViT-S/14, full data (46,283 crops, 4 renderers) | 9,571 | 1.03 | 47.7% | 11.0% | 292.0 | 0.109 | 0.208 | 83.2 / 334.0 / 556.5 |
| Run A: ResNet-50, Bing + X-Plane (15,925 crops) | 9,571 | 1.43 | 24.8% | 17.8% | 340.2 | 0.166 | 0.25 | 107.8 / 400.7 / 621.6 |
| ResNet-50, Bing subset (4,599 crops) | 9,571 | 1.59 | 16.0% | 20.3% | 394.5 | 0.191 | 0.257 | 114.5 / 449.6 / 697.1 |
| DINOv2, Bing subset (4,599 crops) | 9,571 | 1.44 | 22.7% | 17.4% | 360.8 | 0.141 | 0.253 | 115.7 / 428.0 / 678.7 |

Paired differences (first minus second; negative = first is better), median, 95% CI:

- full_resnet50 vs yolo_corner_px: -0.29 px (-0.3 to -0.27), better on 73.7%, n = 9,571
- full_resnet50 vs yolo_pos_m: -28.98 m (-40.03 to -18.39), better on 55.9%, n = 9,571
- full_dinov2 vs yolo_corner_px: -0.26 px (-0.27 to -0.24), better on 73.9%, n = 9,571
- full_dinov2 vs yolo_pos_m: -21.96 m (-32.65 to -10.96), better on 53.5%, n = 9,571
- full_resnet50 vs full_dinov2_pos_m: -7.02 m (-17.06 to 1.97), better on 53.3%, n = 9,571
- full_resnet50 vs full_dinov2_corner_px: -0.03 px (-0.04 to -0.02), better on 51.5%, n = 9,571
- full_resnet50 vs resnet50_bing_pos_m: -109.53 m (-121.09 to -97.15), better on 63.9%, n = 9,571
- full_resnet50 vs runA_pos_m: -55.2 m (-70.07 to -44.19), better on 61.4%, n = 9,571
- full_dinov2 vs dinov2_bing_pos_m: -68.78 m (-81.31 to -57.2), better on 61%, n = 9,571

Full-data ResNet-50: >3 px corner error 4.6% (YOLO 9.0%); median distance error 282.3 m; true-corner floor 80.1 m (near <2.5 km: 16.2 / mid 2.5-4.5 km: 95.7 / far >4.5 km: 194.3).

## All 4 training renderers

| Model | n | Corner px | ≤1 px | >1 km pos | Position m | Lateral ° | Glide ° | near / mid / far pos m |
|---|---|---|---|---|---|---|---|---|
| YOLOv8-Pose (released) | 35,857 | 1.42 | 24.9% | 13.7% | 311.4 | 0.138 | 0.207 | 89.8 / 362.4 / 569.6 |
| ResNet-50, full data (46,283 crops, 4 renderers) | 35,857 | 1.08 | 43.7% | 8.9% | 239.1 | 0.109 | 0.175 | 62.9 / 285.0 / 489.5 |
| DINOv2 ViT-S/14, full data (46,283 crops, 4 renderers) | 35,857 | 1.1 | 42.5% | 9.5% | 253.1 | 0.104 | 0.176 | 69.1 / 291.4 / 510.6 |
| Run A: ResNet-50, Bing + X-Plane (15,925 crops) | 35,857 | 1.23 | 34.1% | 11.3% | 264.9 | 0.128 | 0.192 | 72.7 / 306.0 / 520.8 |
| ResNet-50, Bing subset (4,599 crops) | 35,857 | 1.46 | 22.9% | 16.6% | 350.9 | 0.171 | 0.241 | 105.5 / 402.6 / 647.4 |
| DINOv2, Bing subset (4,599 crops) | 35,857 | 1.39 | 26.6% | 16.3% | 339.7 | 0.139 | 0.245 | 97.4 / 401.6 / 666.7 |

Paired differences (first minus second; negative = first is better), median, 95% CI:

- full_resnet50 vs yolo_corner_px: -0.33 px (-0.34 to -0.33), better on 74.5%, n = 35,857
- full_resnet50 vs yolo_pos_m: -72.3 m (-78.19 to -66.67), better on 59.4%, n = 35,857
- full_dinov2 vs yolo_corner_px: -0.32 px (-0.33 to -0.31), better on 74.7%, n = 35,857
- full_dinov2 vs yolo_pos_m: -58.39 m (-64.42 to -53.14), better on 57.1%, n = 35,857
- full_resnet50 vs full_dinov2_pos_m: -13.92 m (-18.42 to -8.87), better on 52.7%, n = 35,857
- full_resnet50 vs full_dinov2_corner_px: -0.02 px (-0.02 to -0.01), better on 51.5%, n = 35,857
- full_resnet50 vs resnet50_bing_pos_m: -111.76 m (-118.45 to -105.84), better on 63.9%, n = 35,857
- full_resnet50 vs runA_pos_m: -25.72 m (-30.54 to -20.51), better on 54.9%, n = 35,857
- full_dinov2 vs dinov2_bing_pos_m: -86.61 m (-92.4 to -80.39), better on 62%, n = 35,857

Full-data ResNet-50: >3 px corner error 5.4% (YOLO 10.9%); median distance error 237.1 m; true-corner floor 82.8 m (near <2.5 km: 17.0 / mid 2.5-4.5 km: 98.4 / far >4.5 km: 205.8).

## Flight Simulator (unseen renderer)

| Model | n | Corner px | ≤1 px | >1 km pos | Position m | Lateral ° | Glide ° | near / mid / far pos m |
|---|---|---|---|---|---|---|---|---|
| ResNet-50, full data (46,283 crops, 4 renderers) | 11,334 | 1.4 | 20.9% | 10.8% | 262.7 | 0.118 | 0.207 | 85.2 / 314.4 / 566.9 |
| DINOv2 ViT-S/14, full data (46,283 crops, 4 renderers) | 11,334 | 1.29 | 26.6% | 10.0% | 227.0 | 0.094 | 0.173 | 47.6 / 276.0 / 548.4 |
| Run A: ResNet-50, Bing + X-Plane (15,925 crops) | 11,334 | 1.5 | 15.6% | 19.5% | 355.2 | 0.137 | 0.227 | 72.4 / 443.8 / 788.2 |
| ResNet-50, Bing subset (4,599 crops) | 11,334 | 1.45 | 19.4% | 16.4% | 343.1 | 0.17 | 0.24 | 106.1 / 414.7 / 694.1 |
| DINOv2, Bing subset (4,599 crops) | 11,334 | 1.29 | 27.8% | 11.9% | 282.3 | 0.119 | 0.21 | 80.9 / 343.5 / 588.9 |

Paired differences (first minus second; negative = first is better), median, 95% CI:

- full_resnet50 vs full_dinov2_pos_m: +35.68 m (26.24 to 45.66), better on 42.4%, n = 11,334
- full_resnet50 vs full_dinov2_corner_px: +0.11 px (0.1 to 0.12), better on 38.5%, n = 11,334
- full_resnet50 vs resnet50_bing_pos_m: -80.45 m (-91.67 to -69.2), better on 60.1%, n = 11,334
- full_resnet50 vs runA_pos_m: -92.58 m (-104.46 to -81.92), better on 59%, n = 11,334
- full_dinov2 vs dinov2_bing_pos_m: -55.33 m (-64.6 to -46.19), better on 58.8%, n = 11,334

Full-data ResNet-50: >3 px corner error 2.8%; median distance error 260.9 m; true-corner floor 86.4 m (near <2.5 km: 19.1 / mid 2.5-4.5 km: 105.9 / far >4.5 km: 210.2).
