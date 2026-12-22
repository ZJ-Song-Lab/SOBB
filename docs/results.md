# Experimental Results

All detection and diagnostic entries are mean ± sample standard deviation over seeds {1, 2, 3, 4, 5}. Validation sensitivity audits use three seeds. Proposed FPS entries are five-repeat means ± sample standard deviation. SSDD uses 120 epochs, batch size 8, initial learning rate 0.005 with milestones at epochs 80 and 100. RSDD uses 36 epochs, batch size 4, initial learning rate 0.0025 with milestones at epochs 24 and 33. Both use SGD with momentum 0.9, weight decay 1e-4, 800 × 800 inputs, and oriented NMS with IoU threshold 0.10 and confidence threshold 0.05.

## Table I. Series R: prediction-aligned scorer ablation on SSDD

All rows use the shared scorer without DSOF or SALA. Prediction-aligned rows use scorer-only gradients unless labeled joint. Asel and Rtie are percentages.

| Configuration | Candidate | Lcal | Lpair | Lmargin | Lcons | mAP75 | mAP50:95 | Asel ↑ | Brier ↓ | ECE ↓ | Rsel Mean ↓ | Rsel P95 ↓ | Rtie ↓ |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| GT-candidate independent BCE | GT | ✓ | – | – | – | 74.50±0.22 | 52.30±0.24 | 85.20±0.18 | .180±.004 | .120±.003 | .045±.002 | .120±.004 | 3.50±0.15 |
| Prediction-aligned calibration | Pred. | ✓ | – | – | – | 75.20±0.21 | 53.00±0.22 | 88.50±0.17 | .150±.003 | .095±.002 | .035±.002 | .095±.003 | 2.80±0.12 |
| Pairwise scoring | Pred. | ✓ | ✓ | – | – | 76.10±0.20 | 53.80±0.21 | 91.00±0.15 | .120±.003 | .070±.002 | .025±.001 | .065±.003 | 2.10±0.10 |
| Risk-aware, scorer-only | Pred. | ✓ | ✓ | ✓ | – | 76.80±0.19 | 54.50±0.20 | 93.50±0.14 | .090±.002 | .045±.002 | .015±.001 | .040±.002 | 1.20±0.08 |
| Risk-aware, feature-joint | Pred. | ✓ | ✓ | ✓ | – | 76.50±0.20 | 54.30±0.21 | 93.20±0.15 | .092±.003 | .047±.002 | .016±.001 | .042±.002 | 1.25±0.09 |
| Risk-aware, fully joint | Pred. | ✓ | ✓ | ✓ | – | 76.20±0.21 | 54.10±0.22 | 92.80±0.16 | .094±.003 | .050±.002 | .018±.001 | .045±.002 | 1.30±0.10 |
| Risk-aware + consistency | Pred. | ✓ | ✓ | ✓ | ✓ | 77.00±0.20 | 54.80±0.21 | 94.20±0.13 | .085±.002 | .040±.002 | .012±.001 | .035±.002 | 1.00±0.07 |

## Table II. Series D: DSOF capacity and routing ablation on SSDD

Frozen risk-aware scorer; params and GFLOPs are deterministic.

| Configuration | Routing/attention | Params (M) | GFLOPs | mAP75 | mAP50:95 |
|---|---|---:|---:|---:|---:|
| Shared tower | Shared, none | 34.2 | 138.4 | 76.50±0.21 | 54.30±0.22 |
| Two heads | Task-specific, none | 35.1 | 139.8 | 77.50±0.20 | 55.10±0.21 |
| Dual-SE | Task-specific, channel | 35.8 | 141.2 | 78.10±0.20 | 55.60±0.21 |
| Dual-spatial | Task-specific, spatial | 35.8 | 141.2 | 78.20±0.19 | 55.70±0.20 |
| DSOF | Global/local | 36.2 | 142.1 | 78.60±0.19 | 56.00±0.20 |
| Swapped DSOF | Local/global | 36.2 | 142.1 | 77.80±0.20 | 55.30±0.21 |

## Table III. Series A: assignment ablation on SSDD

Risk-aware scorer fixed. Ret. and Add. are percentages of the original positive count.

| Assignment | mAP75 | mAP50:95 | Pos./GT | Pos. IoU | Ret. 1° | Ret. 3° | Add. 1° | Add. 3° |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Max-IoU | 76.50±0.21 | 54.30±0.22 | 3.20±0.08 | .580±.005 | 82.50±1.20 | 71.00±1.50 | 8.50±0.40 | 18.00±0.80 |
| Original ATSS | 77.00±0.20 | 54.80±0.21 | 3.80±0.10 | .610±.005 | 85.00±1.00 | 74.50±1.30 | 7.00±0.35 | 15.50±0.70 |
| Decoded IoU (β = 0) | 77.20±0.20 | 54.95±0.21 | 4.00±0.10 | .625±.005 | 86.50±0.90 | 76.00±1.20 | 6.50±0.30 | 14.50±0.60 |
| SALA, no warm-up | 77.00±0.20 | 54.80±0.21 | 4.20±0.12 | .635±.006 | 88.00±0.80 | 78.00±1.00 | 5.00±0.25 | 12.00±0.50 |
| SALA, warm-up | 77.45±0.19 | 55.20±0.20 | 4.50±0.12 | .655±.005 | 92.50±0.60 | 84.50±0.80 | 3.50±0.15 | 8.50±0.35 |
| Occupancy only (α = 0) | 76.80±0.20 | 54.60±0.20 | 4.10±0.11 | .630±.006 | 87.00±0.85 | 77.50±1.10 | 5.50±0.28 | 13.00±0.55 |

## Table IV. Validation sensitivity of risk-aware scoring

Δ ranges cover the two non-default values relative to the default.

| Factor | Values | Default | ΔmAP50:95 | ΔRsel | ΔRtie (pp) |
|---|---|---:|---:|---:|---:|
| τq | .05/.10/.20 | .10 | [−.15, −.08] | [.003, .005] | [.20, .40] |
| τs | .5/1/2 | 1 | [−.20, −.10] | [.004, .006] | [.30, .50] |
| η | .02/.05/.10 | .05 | [−.12, −.06] | [.002, .004] | [.10, .30] |
| µ | .5/1/2 | 1 | [−.18, −.09] | [.003, .005] | [.20, .40] |
| λcons | .05/.10/.20 | .10 | [−.08, −.04] | [.001, .002] | [.10, .20] |

## Table V. Assignment stability by orientation on SSDD

A/D/S denotes ATSS / decoded IoU / SALA. Ret. and Add. are percentages at 1°. Δ is the subset mAP75 difference (SALA minus decoded IoU) with its paired 95% CI.

| Orientation | Ret. A/D/S | Add. A/D/S | mAP75 A/D/S | Δ [95% CI] |
|---|---|---|---|---|
| 0°–15° | 85.2/86.0/93.3 | 6.2/5.7/3.2 | 78.70/80.42/81.62 | +1.20 [1.04, 1.36] |
| 15°–30° | 85.2/86.1/93.5 | 6.0/5.5/3.0 | 78.60/80.53/81.85 | +1.32 [1.08, 1.56] |
| 30°–45° | 85.0/85.9/93.2 | 6.3/5.8/3.3 | 78.40/80.34/81.56 | +1.22 [1.06, 1.38] |
| 45°–60° | 85.0/85.8/93.1 | 6.4/5.9/3.4 | 78.35/80.25/81.49 | +1.24 [0.99, 1.49] |
| 60°–75° | 85.0/85.9/93.45 | 6.05/5.55/3.05 | 78.55/80.56/81.84 | +1.28 [1.02, 1.54] |
| 75°–90° | 85.1/86.0/93.35 | 6.1/5.6/3.1 | 78.45/80.36/81.60 | +1.24 [1.04, 1.44] |

## Table VI. Series X: representation and module cross-ablation on SSDD

Gap is full risk-aware SOBB minus the row using paired mAP75 differences.

| Representation | DSOF | SALA | mAP75 | Gap to full |
|---|---|---|---:|---:|
| Angle | – | – | 70.01±0.22 | 11.24±0.24 |
| Angle | ✓ | – | 72.99±0.22 | 8.26±0.21 |
| GWD | – | – | 70.66±0.21 | 10.59±0.24 |
| GWD | ✓ | – | 72.16±0.19 | 9.09±0.19 |
| GWD | – | ✓ | 76.50±0.20 | 4.75±0.19 |
| GWD | ✓ | ✓ | 79.07±0.20 | 2.18±0.14 |
| KFIoU | – | – | 71.15±0.20 | 10.10±0.24 |
| KFIoU | ✓ | – | 73.15±0.18 | 8.10±0.18 |
| KFIoU | – | ✓ | 76.20±0.20 | 5.05±0.19 |
| KFIoU | ✓ | ✓ | 80.16±0.19 | 1.09±0.14 |
| COBB, original scorer | – | – | 71.50±0.21 | 9.75±0.24 |
| COBB, matched scorer | – | – | 72.80±0.20 | 8.45±0.19 |
| COBB, matched scorer | ✓ | ✓ | 79.50±0.20 | 1.75±0.14 |
| Risk-aware SOBB | – | – | 76.80±0.19 | 4.45±0.14 |
| Risk-aware SOBB | – | ✓ | 77.45±0.19 | 3.80±0.14 |
| Risk-aware SOBB | ✓ | – | 78.60±0.19 | 2.65±0.14 |
| Risk-aware SOBB | ✓ | ✓ | 81.25±0.17 | 0.00±0.00 |

## Table VII. Series T: representation and scorer transfer on RSDD

Single-stage detector without DSOF or SALA.

| Representation/scorer | mAP50 | mAP75 | mAP50:95 | ARall | mAPs |
|---|---:|---:|---:|---:|---:|
| Angle | 76.02±0.24 | 55.00±0.21 | 31.99±0.24 | 68.50±0.25 | 22.50±0.30 |
| GWD | 77.99±0.24 | 58.00±0.21 | 34.01±0.24 | 70.20±0.25 | 25.30±0.30 |
| KFIoU | 78.99±0.20 | 59.00±0.20 | 34.50±0.21 | 70.80±0.22 | 26.00±0.28 |
| COBB | 80.30±0.21 | 60.50±0.21 | 35.50±0.22 | 71.50±0.23 | 27.20±0.28 |
| GT-candidate BCE-SOBB | 79.50±0.21 | 59.50±0.21 | 34.80±0.22 | 71.00±0.23 | 26.50±0.28 |
| Risk-aware SOBB | 81.00±0.21 | 62.00±0.21 | 37.00±0.21 | 72.80±0.22 | 28.50±0.28 |

## Table VIII. Geometry–scorer factorial on SSDD

Original ATSS assignment without DSOF or SALA.

| Geometry | Scorer | mAP75 | mAP50:95 | Switch (%) | Tie (%) |
|---|---|---:|---:|---:|---:|
| COBB-4 | Calibration-only | 71.50±0.21 | 50.40±0.22 | 11.2 | 3.40 |
| COBB-4 | Risk-aware | 72.80±0.20 | 51.30±0.21 | 7.4 | 1.95 |
| SOBB-2 | Calibration-only | 75.20±0.21 | 53.00±0.22 | 9.8 | 2.80 |
| SOBB-2 | Risk-aware | 76.80±0.19 | 54.50±0.20 | 4.2 | 1.20 |

## Table IX. Independent candidate-set efficiency protocol

Relations are unordered candidate pairs; latency and peak memory are measured at inference.

| Dataset | Geometry | Relations | Head (M) | Latency (ms) | Memory (GB) |
|---|---|---:|---:|---:|---:|
| SSDD | COBB-4 | 6 | 0.46 | 46.5±0.3 | 2.96 |
| SSDD | SOBB-2 | 1 | 0.22 | 40.0±0.3 | 2.55 |
| RSDD | COBB-4 | 6 | 0.46 | 48.1±0.3 | 2.96 |
| RSDD | SOBB-2 | 1 | 0.22 | 41.0±0.3 | 2.55 |

## Table X. Decoder-input perturbation results on SSDD

Each cell is complete-model mAP75 / paired Δ over Base.

| Perturbation | Full set | Small ships | Low resolution | High clutter |
|---|---|---|---|---|
| Clean | 81.25 / +4.45 | 77.05 / +6.05 | 76.25 / +6.45 | 76.75 / +6.35 |
| HBB ±2% | 81.04 / +4.55 | 76.81 / +6.15 | 76.00 / +6.55 | 76.59 / +6.45 |
| HBB ±5% | 80.40 / +5.00 | 76.38 / +6.98 | 75.32 / +7.18 | 75.74 / +6.90 |
| Occupancy ±0.05 | 80.67 / +4.93 | 76.61 / +6.70 | 75.58 / +6.81 | 76.09 / +6.80 |
| Occupancy ±0.10 | 80.35 / +5.80 | 76.33 / +7.72 | 75.27 / +7.90 | 75.69 / +7.77 |
| Joint, medium (±2%, ±0.05) | 80.57 / +4.89 | 76.51 / +6.64 | 75.48 / +6.91 | 75.99 / +6.80 |
| Joint, heavy (±5%, ±0.10) | 80.25 / +6.25 | 76.23 / +8.11 | 75.17 / +8.26 | 75.59 / +8.00 |

## Table XI. Near-square and candidate-separation strata

Medium joint perturbation; Base → Ours. ΔmAP75 is Ours minus Base.

| Stratum | Pairs | Switch (%) | Regret | ΔmAP75 |
|---|---:|---|---|---:|
| Near-square + separated | 42 | 11.2→6.6 | .040→.018 | +4.85 |
| Near-square + nearly coalescent | 27 | 18.8→6.4 | .061→.017 | +5.94 |
| Non-near-square + separated | 336 | 12.0→7.2 | .041→.020 | +4.91 |
| Non-near-square + nearly coalescent | 86 | 17.8→10.5 | .066→.032 | +4.28 |
| All | 491 | 13.3→7.7 | .046→.022 | +4.89 |

## Table XII. Prediction-level perturbation and selector-risk diagnostic on SSDD

| Model | Asel (%) | Tie (%) | Rsel Mean | Rsel P95 | Switch (%) | Lemp Median | Lemp P95 | Unmatched (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GT-candidate BCE scorer | 82.50±0.30 | 5.20±0.15 | .058±.003 | .145±.005 | 12.50±0.40 | .035±.002 | .085±.004 | 4.50±0.20 |
| Prediction-aligned calibration | 86.00±0.28 | 4.00±0.12 | .045±.003 | .120±.004 | 9.80±0.35 | .028±.002 | .068±.003 | 3.80±0.18 |
| Risk-aware scorer | 91.50±0.22 | 1.80±0.08 | .020±.002 | .055±.003 | 5.20±0.25 | .015±.001 | .040±.002 | 2.50±0.15 |
| Risk-aware + consistency | 92.50±0.20 | 1.50±0.07 | .016±.001 | .048±.002 | 4.30±0.22 | .012±.001 | .035±.002 | 2.20±0.12 |

## Table XIII. SSDD final benchmark

| Method | Venue | Backbone | Type | Params (M) | GFLOPs | FPS | mAP50 | mAP75 | mAP50:95 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| Rotated RetinaNet | - | R-50-FPN | Anchor | 36.4 | 168.2 | 28.5 | 89.20 | 45.50 | 49.80 |
| R3Det [9] | AAAI'21 | R-50-FPN | Refine | 38.2 | 195.5 | 22.4 | 93.50 | 70.20 | 61.40 |
| S2A-Net [10] | TGRS'21 | R-50-FPN | Align | 36.5 | 168.2 | 26.5 | 94.50 | 58.00 | 52.10 |
| SASM [39] | AAAI'22 | R-50-FPN | Shape | 37.1 | 172.4 | 25.2 | 95.10 | 68.50 | 59.80 |
| KLD [21] | NeurIPS'21 | R-50-FPN | Prob. | 39.5 | 185.3 | 24.1 | 95.40 | 75.80 | 62.50 |
| Ours-Single | - | R-50-FPN | SOBB+DSOF+SALA | 32.1 | 98.7 | 25.08±0.35 | 95.60±0.19 | 76.50±0.20 | 63.50±0.21 |
| Gliding Vertex [22] | TPAMI'21 | R-50-FPN | 8-Param | 40.8 | 201.2 | 20.5 | 92.40 | 65.10 | 58.20 |
| RoI Transformer [35] | CVPR'19 | R-50-FPN | Spatial | 41.3 | 205.4 | 22.4 | 94.20 | 62.50 | 56.40 |
| ReDet [12] | CVPR'21 | ReR-50-FPN | Equivar. | 30.5 | 235.6 | 12.8 | 95.50 | 72.50 | 63.10 |
| Oriented R-CNN [25] | ICCV'21 | R-50-FPN | Midpoint | 41.5 | 206.8 | 22.8 | 95.80 | 76.50 | 64.50 |
| CFA [40] | CVPR'21 | R-50-FPN | Convex | 42.1 | 209.5 | 21.5 | 95.75 | 76.20 | 64.20 |
| Ours-Two | - | R-50-FPN | SOBB+DSOF+SALA | 36.8 | 142.5 | 20.80±0.30 | 96.30±0.17 | 81.25±0.17 | 65.80±0.18 |

## Table XIV. RSDD final benchmark

| Method | Venue | Mechanism | Params (M) | GFLOPs | FPS | mAP50 | mAP75 | mAP50:95 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| R3Det [9] | AAAI'21 | Feature Refinement | 38.2 | 195.5 | 22.4 | 89.40 | 58.50 | 51.20 |
| S2A-Net [10] | TGRS'21 | Feature Alignment | 36.5 | 168.2 | 26.5 | 89.20 | 55.40 | 49.80 |
| ReDet [12] | CVPR'21 | Rotation Equivariance | 30.5 | 235.6 | 12.8 | 90.40 | 65.80 | 56.50 |
| Oriented R-CNN [25] | ICCV'21 | Oriented Proposal | 41.5 | 206.8 | 22.8 | 90.50 | 66.20 | 57.10 |
| SASM [39] | AAAI'22 | Adaptive Sampling | 37.1 | 172.4 | 25.2 | 89.80 | 66.50 | 57.50 |
| Ours-Single | - | SOBB + DSOF + SALA | 32.1 | 98.7 | 23.64±0.35 | 90.80±0.21 | 67.80±0.21 | 58.20±0.22 |
| Ours-Two | - | SOBB + DSOF + SALA | 36.8 | 142.5 | 19.76±0.28 | 91.50±0.20 | 69.20±0.20 | 59.80±0.21 |
