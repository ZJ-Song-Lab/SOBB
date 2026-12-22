# SOBB Framework

## Repository Structure

```text
SOBB/
├── docs/                          Documentation and figures
│   └── images/                    Figures 1–11
└── SOBB/
    ├── configs/preprocess/        SSDD, SSDD+, and RSDD preprocessing configs
    ├── python/sobb/               JDet/Jittor implementation
    │   ├── config/                Configuration loader
    │   ├── data/                  Datasets, transforms, and preprocessing
    │   ├── models/
    │   │   ├── boxes/             SOBB geometry, coders, assigners, anchor targets
    │   │   ├── losses/            SmoothL1, GWD, KFIoU, and classification losses
    │   │   ├── networks/          S2ANet and RoI Transformer pipelines
    │   │   ├── roi_heads/         S2ANetHead, SOBBHead, and bbox heads
    │   │   └── utils/             DSOF and candidate scorers
    │   ├── ops/                   Bounding-box transforms
    │   └── runner/                Training, validation, and testing
    ├── projects/s2anet/configs/   Main, ablation, and representation configs
    ├── results/                   Result tables, manifest, and command catalog
    ├── tests/                     Unit and integration tests
    └── tools/                     Training, testing, preprocessing, and evaluation
```

## Core Modules

| Module | File | Function |
|---|---|---|
| Analytic geometry | `python/sobb/models/boxes/sobb_ops.py` | Encoding, two-candidate decoding, occupancy ratio, risk-aware scoring losses, consistency loss |
| DSOF and scorers | `python/sobb/models/utils/dsof.py` | DSOF routing modes and shared candidate scorers for single-stage and two-stage heads |
| SALA | `python/sobb/models/boxes/assigner.py` | Decoded-candidate quality, occupancy consistency, adaptive threshold, beta warm-up |
| Anchor targets | `python/sobb/models/boxes/anchor_target.py` | Single-stage target construction with predicted boxes and detached occupancy prediction |
| Two-stage head | `python/sobb/models/roi_heads/sobb_head.py` | 7-parameter regression, risk-aware scorer loss, paired-view consistency |
| Single-stage head | `python/sobb/models/roi_heads/s2anet_head.py` | Feature alignment, DSOF routing, SOBB decoding, risk-aware scorer loss |
| Two-stage pipeline | `python/sobb/models/networks/roi_transformer.py` | RRoI learner, SALA proposal assignment, SOBB refinement head |
| Single-stage pipeline | `python/sobb/models/networks/s2anet.py` | Feature alignment and oriented detection head |

## Configuration Families

| Family | Directory | Tables |
|---|---|---|
| Main models | `projects/s2anet/configs/` | Tables XIII–XIV |
| Scorer ablation R01–R07 | `projects/s2anet/configs/ablations/r*_ssdd.py` | Table I |
| DSOF ablation D01–D06 | `projects/s2anet/configs/ablations/d*_ssdd.py` | Table II |
| Assignment ablation A01–A06 | `projects/s2anet/configs/ablations/a*_ssdd.py` | Table III |
| Representation transfer T01–T05 | `projects/s2anet/configs/repr/` | Table VII |

## Result Files

- `docs/results.md`: Tables I–XIV with experimental protocol.
- `results/paper_results.json`: Structured table values.
- `results/configuration_reuse_map.json`: Experiment IDs, configuration paths, and commands.
- `results/MANIFEST.json`: SHA-256 checksums for result files.
