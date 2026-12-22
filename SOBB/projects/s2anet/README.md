# S2ANet / SOBB Configurations

Run commands from the inner `SOBB/` directory.

## Main Configurations

| Dataset | Model | Config |
|---|---|---|
| SSDD | Two-stage SOBB | `configs/roitransformer_r50_fpn_1x_ssdd.py` |
| SSDD | Single-stage SOBB | `configs/s2anet_r50_fpn_1x_ssdd.py` |
| SSDD+ | Single-stage SOBB | `configs/s2anet_r50_fpn_1x_ssdd_plus.py` |
| RSDD | Two-stage SOBB | `configs/roitransformer_r50_fpn_1x_rsdd.py` |
| RSDD | Single-stage SOBB | `configs/s2anet_r50_fpn_1x_rsdd.py` |

## Ablation Configurations

- `configs/ablations/r01_gt_bce_ssdd.py` to `r07_consistency_ssdd.py`: Series R scorer ablation (Table I).
- `configs/ablations/d01_shared_tower_ssdd.py` to `d06_swapped_ssdd.py`: Series D DSOF routing ablation (Table II).
- `configs/ablations/a01_max_iou_ssdd.py` to `a06_occupancy_only_ssdd.py`: Series A assignment ablation (Table III).
- `configs/repr/`: Series T representation transfer configs on RSDD (Table VII).

## Commands

```shell
python tools/run_net.py --config-file projects/s2anet/configs/roitransformer_r50_fpn_1x_ssdd.py --seed 1 --no-resume
python tools/run_net.py --config-file projects/s2anet/configs/roitransformer_r50_fpn_1x_ssdd.py --task test --checkpoint latest
python results/reproduce_experiments.py --list
```
