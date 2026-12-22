# SOBB: Occupancy-Derived OBB Candidates with Risk-Aware Pairwise Scoring for SAR Ship Detection

Zijing Song, Xiaoyu Zhang, and Panlong Tan

This repository contains the JDet/Jittor implementation, configurations, and result tables for SOBB.

## Overview

SOBB is an oriented bounding-box detector for SAR ship detection. An outer horizontal bounding box (HBB) and an occupancy ratio define two analytic oriented bounding-box (OBB) candidates. A shared risk-aware scorer selects one candidate. Decoupled Shape–Orientation Feature (DSOF) routing supplies task-specific features to scale and alignment branches, and Shape-Assisted Label Assignment (SALA) combines IoU with occupancy consistency.

<img src="docs/images/fig1_hbb_vs_obb.jpg" width="420" alt="Figure 1: HBBs and OBBs in a dense SAR scene">

*Fig. 1. HBBs (green) and OBBs (yellow) in a dense SAR scene with red object masks.*

<img src="docs/images/fig2_representation_discontinuity.png" width="420" alt="Figure 2: Representation discontinuity examples">

*Fig. 2. Representation boundary and near-square ambiguity in oriented box regression.*

## Method

### Analytic Two-Candidate Geometry

For an outer HBB of width `w` and height `h` with origin at its lower-left corner, an intercept pair `(x, y)` defines four vertices:

```text
V1 = (x, 0),  V2 = (0, y),  V3 = (w - x, h),  V4 = (w, h - y)
```

The intercept pair satisfies:

```text
y(h - y) = x(w - x)
S = [x*y + (h - y)(w - x)] / (w*h)
```

The two analytic OBB candidates use:

```text
C1 = (w^2 - h^2) / 4
C2 = w*h*(2S - 1) / 4
R  = sqrt(C1^2 + 4*C2^2)
A  = sqrt((R + C1) / 2)
B  = sqrt((R - C1) / 2)
(x1, y1) = (w/2 + A, h/2 + sigma(C2)*B)
(x2, y2) = (w/2 - A, h/2 - sigma(C2)*B)
```

The head predicts `(t_x, t_y, t_w, t_h, z_s, s_1, s_2)`. Occupancy is decoded as `t_s = clip(sigmoid(z_s), eps, 1 - eps)` and `S = 1 - t_s`. Candidate scores `s_1` and `s_2` are produced by the shared scorer from `(a_k / w_hat, b_k / h_hat, log(w_hat / h_hat), S)`.

<img src="docs/images/fig3_geometry.jpg" width="450" alt="Figure 3: Analytic geometry">

*Fig. 3. HBB-to-OBB candidate geometry.*

![Figure 4: SOBB framework](docs/images/fig4_sobb_architecture.jpg)

*Fig. 4. SOBB detector architecture.*

### Decoupled Shape-Orientation Feature (DSOF)

DSOF routes an aligned feature map `X` into a scale-aware stream `F_scale` and an alignment-aware stream `F_align`. The scale stream uses global channel attention; the alignment stream uses local spatial attention. The regression towers produce the scale tuple `(t_w, t_h, t_s)` and the alignment tuple `(t_x, t_y)`.

![Figure 5: DSOF module](docs/images/fig5_dsof.jpg)

*Fig. 5. DSOF routing module.*

### Risk-Aware Pairwise Scoring

For candidate set `P_k` (`k = 1, 2`), `q_k = IoU(sg(P_k), G)` and candidate separation is `D = 1 - IoU(sg(P_1), sg(P_2))`. The risk-aware scorer loss combines three terms:

- **Calibration:** binary cross-entropy between `sigmoid(l_k)` and `q_k`.
- **Pairwise ranking:** KL divergence between the target distribution `softmax(q / tau_q)` and the predicted distribution `softmax(l / tau_s)`.
- **Margin:** hinge loss on `l_1 - l_2` with margin term `mu * D * g`, activated when `g > eta`, where `g = |q_1 - q_2|` and `y = sign(q_1 - q_2)`.

Default values are `eta = 0.05`, `mu = 1`, `tau_q = 0.10`, and `tau_s = 1`.

The optional candidate-set consistency term is the KL divergence between the detached predicted distribution at `x` and the permuted distribution at the perturbed view `T(x)`. The permutation minimizes detached polygon distance over the two candidate permutations.

### Shape-Assisted Label Assignment (SALA)

SALA keeps ATSS-style center-distance candidate collection and computes the quality statistic:

```text
Q   = IoU^alpha * C_S^beta
C_S = clip(1 - |S_pred - S_gt|, 0, 1)
```

The adaptive threshold is `T = mu_Q + sigma_Q` with `alpha = 1`, `beta_max = 1`, and `k = 9`. During assignment, `S_pred = 1 - t_s` is detached; `beta` ramps from 0 to 1 over epochs 5-10.

![Figure 6: SALA assignment](docs/images/fig6_sala.jpg)

*Fig. 6. SALA assignment on slender ships.*

## Results

SSDD two-stage SOBB reaches 81.25 ± 0.17 mAP75, 65.80 ± 0.18 mAP50:95, and 20.80 ± 0.30 FPS. RSDD two-stage SOBB reaches 69.20 ± 0.20 mAP75, 59.80 ± 0.21 mAP50:95, and 19.76 ± 0.28 FPS. Full tables I–XIV are in [docs/results.md](docs/results.md) and [results/paper_results.json](SOBB/results/paper_results.json).

| Dataset | Method | mAP50 | mAP75 | mAP50:95 | FPS |
|---|---|---:|---:|---:|---:|
| SSDD | SOBB-Single | 95.60±0.19 | 76.50±0.20 | 63.50±0.21 | 25.08±0.35 |
| SSDD | SOBB-Two | 96.30±0.17 | 81.25±0.17 | 65.80±0.18 | 20.80±0.30 |
| RSDD | SOBB-Single | 90.80±0.21 | 67.80±0.21 | 58.20±0.22 | 23.64±0.35 |
| RSDD | SOBB-Two | 91.50±0.20 | 69.20±0.20 | 59.80±0.21 | 19.76±0.28 |

![Figure 7: SALA hyperparameter sensitivity](docs/images/fig7_sala_sensitivity.png)

*Fig. 7. SALA hyperparameter sensitivity on SSDD.*

![Figure 8: Orientation sensitivity](docs/images/fig8_orientation_sensitivity.png)

*Fig. 8. Orientation sensitivity and gains.*

![Figure 9: Decoder sensitivity](docs/images/fig9_decoder_sensitivity.png)

*Fig. 9. Decoder sensitivity.*

![Figure 10: Complex-scene detections](docs/images/fig10_complex_scene.jpg)

*Fig. 10. Detection results in complex inshore scenes.*

![Figure 11: Grad-CAM comparison](docs/images/fig11_gradcam.jpg)

*Fig. 11. Grad-CAM comparison.*

## Installation

Requirements: Linux, macOS, or WSL; Python ≥ 3.7; Jittor ≥ 1.3.0.

```shell
git clone https://github.com/ZJ-Song-Lab/SOBB.git
cd SOBB/SOBB
python -m pip install -r requirements.txt
python setup.py develop
```

## Datasets

- SSDD/SSDD+: [docs/ssdd.md](docs/ssdd.md)
- RSDD: [docs/rsdd.md](docs/rsdd.md)
- DOTA: [docs/dota.md](docs/dota.md)

## Training and Evaluation

Set the dataset path in the selected configuration before training.

```shell
python tools/run_net.py --config-file projects/s2anet/configs/roitransformer_r50_fpn_1x_ssdd.py --seed 1 --work-dir work_dirs/sobb_ssdd_seed1 --no-resume
python tools/run_net.py --config-file projects/s2anet/configs/roitransformer_r50_fpn_1x_ssdd.py --task test --checkpoint latest
```

Main configurations:

| Dataset | Model | Configuration |
|---|---|---|
| SSDD | Two-stage SOBB | `SOBB/projects/s2anet/configs/roitransformer_r50_fpn_1x_ssdd.py` |
| SSDD | Single-stage SOBB | `SOBB/projects/s2anet/configs/s2anet_r50_fpn_1x_ssdd.py` |
| RSDD | Two-stage SOBB | `SOBB/projects/s2anet/configs/roitransformer_r50_fpn_1x_rsdd.py` |
| RSDD | Single-stage SOBB | `SOBB/projects/s2anet/configs/s2anet_r50_fpn_1x_rsdd.py` |

Reproduction command groups:

```shell
python results/reproduce_experiments.py --list
python results/reproduce_experiments.py --group ablation
python results/reproduce_experiments.py --group dsof
python results/reproduce_experiments.py --group assignment
python results/reproduce_experiments.py --group representation
```

Run commands from the inner `SOBB/` directory. Experiment-to-configuration mappings are in [results/configuration_reuse_map.json](SOBB/results/configuration_reuse_map.json).

## Repository Layout

```text
.
├── docs/                       Method, dataset, visualization, and result documents
│   └── images/                 Figures 1–11
└── SOBB/
    ├── python/sobb/            JDet/Jittor model, boxes, losses, and runner code
    ├── projects/s2anet/        SSDD/RSDD configurations
    ├── results/                Result tables, manifest, and command catalog
    └── tools/                  Training, testing, and evaluation scripts
```

## Citation

```bibtex
@article{sobb2026,
  title={SOBB: Occupancy-Derived OBB Candidates with Risk-Aware Pairwise Scoring for SAR Ship Detection},
  author={Song, Zijing and Zhang, Xiaoyu and Tan, Panlong},
  journal={IEEE Transactions on Aerospace and Electronic Systems},
  year={2026}
}
```
