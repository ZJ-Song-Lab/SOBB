"""Training and evaluation command catalog for SOBB experiments.

Every configuration uses seeds {1, 2, 3, 4, 5}; each seed has its own
work directory and runs with --no-resume. The reported tables are stored in
results/paper_results.json and docs/results.md.

Usage:
    python results/reproduce_experiments.py --list
    python results/reproduce_experiments.py --group main
    python results/reproduce_experiments.py --group ablation
    python results/reproduce_experiments.py --group dsof
    python results/reproduce_experiments.py --group assignment
    python results/reproduce_experiments.py --group representation
    python results/reproduce_experiments.py --group threshold
    python results/reproduce_experiments.py --group calibration
    python results/reproduce_experiments.py --all
    python results/reproduce_experiments.py --group ablation --run
"""

import argparse
import os
import subprocess
import sys

SEEDS = [1, 2, 3, 4, 5]
RUN_NET = os.path.join("tools", "run_net.py")
PYTHON = sys.executable
CONFIG_DIR = os.path.join("projects", "s2anet", "configs")


def _work_dir(config_file, seed, prefix=None):
    base = os.path.splitext(os.path.basename(config_file))[0]
    if prefix:
        base = "{}_{}".format(prefix, base)
    return os.path.join("work_dirs", "{}_seed{}".format(base, seed))


def _train_cmd(config_file, seed, prefix=None):
    return [
        PYTHON, RUN_NET,
        "--config-file", config_file,
        "--seed", str(seed),
        "--work-dir", _work_dir(config_file, seed, prefix),
        "--no-resume",
    ]


def _eval_cmd(config_file, seed, prefix=None, opts=None):
    cmd = [
        PYTHON, RUN_NET,
        "--config-file", config_file,
        "--task", "test",
        "--work-dir", _work_dir(config_file, seed, prefix),
        "--checkpoint", "latest",
    ]
    if opts:
        cmd.append("--cfg-options")
        cmd.extend(opts)
    return cmd


def _seeded_group(configs, prefix=None):
    cmds = []
    for label, cfg in configs:
        for seed in SEEDS:
            cmds.append((_train_cmd(cfg, seed, prefix),
                         "Train {} seed={}".format(label, seed)))
        for seed in SEEDS:
            cmds.append((_eval_cmd(cfg, seed, prefix),
                         "Eval {} seed={}".format(label, seed)))
    return cmds


MAIN_CONFIGS = [
    ("SSDD two-stage", os.path.join(CONFIG_DIR, "roitransformer_r50_fpn_1x_ssdd.py")),
    ("SSDD single-stage", os.path.join(CONFIG_DIR, "s2anet_r50_fpn_1x_ssdd.py")),
    ("RSDD two-stage", os.path.join(CONFIG_DIR, "roitransformer_r50_fpn_1x_rsdd.py")),
    ("RSDD single-stage", os.path.join(CONFIG_DIR, "s2anet_r50_fpn_1x_rsdd.py")),
]

FINAL_CONFIGS = [
    ("SSDD two-stage trainval", os.path.join(CONFIG_DIR, "roitransformer_r50_fpn_1x_ssdd_trainval.py")),
    ("RSDD two-stage trainval", os.path.join(CONFIG_DIR, "roitransformer_r50_fpn_1x_rsdd_trainval.py")),
]

ABLATION_CONFIGS = [
    ("R01 GT-candidate independent BCE", os.path.join(CONFIG_DIR, "ablations", "r01_gt_bce_ssdd.py")),
    ("R02 prediction-aligned calibration", os.path.join(CONFIG_DIR, "ablations", "r02_pred_aligned_ssdd.py")),
    ("R03 pairwise scoring", os.path.join(CONFIG_DIR, "ablations", "r03_pairwise_ssdd.py")),
    ("R04 risk-aware scorer-only", os.path.join(CONFIG_DIR, "ablations", "r04_risk_aware_ssdd.py")),
    ("R05 risk-aware feature-joint", os.path.join(CONFIG_DIR, "ablations", "r05_feature_joint_ssdd.py")),
    ("R06 risk-aware fully joint", os.path.join(CONFIG_DIR, "ablations", "r06_fully_joint_ssdd.py")),
    ("R07 risk-aware consistency", os.path.join(CONFIG_DIR, "ablations", "r07_consistency_ssdd.py")),
]

DSOF_CONFIGS = [
    ("D01 shared tower", os.path.join(CONFIG_DIR, "ablations", "d01_shared_tower_ssdd.py")),
    ("D02 two heads", os.path.join(CONFIG_DIR, "ablations", "d02_two_heads_ssdd.py")),
    ("D03 dual-SE", os.path.join(CONFIG_DIR, "ablations", "d03_dual_se_ssdd.py")),
    ("D04 dual-spatial", os.path.join(CONFIG_DIR, "ablations", "d04_dual_spatial_ssdd.py")),
    ("D05 DSOF", os.path.join(CONFIG_DIR, "ablations", "d05_dsof_ssdd.py")),
    ("D06 swapped DSOF", os.path.join(CONFIG_DIR, "ablations", "d06_swapped_ssdd.py")),
]

ASSIGNMENT_CONFIGS = [
    ("A01 Max-IoU", os.path.join(CONFIG_DIR, "ablations", "a01_max_iou_ssdd.py")),
    ("A02 original ATSS", os.path.join(CONFIG_DIR, "ablations", "a02_original_atss_ssdd.py")),
    ("A03 decoded IoU", os.path.join(CONFIG_DIR, "ablations", "a03_decoded_iou_ssdd.py")),
    ("A04 SALA no warm-up", os.path.join(CONFIG_DIR, "ablations", "a04_sala_no_warmup_ssdd.py")),
    ("A05 SALA warm-up", os.path.join(CONFIG_DIR, "ablations", "a05_sala_warmup_ssdd.py")),
    ("A06 occupancy only", os.path.join(CONFIG_DIR, "ablations", "a06_occupancy_only_ssdd.py")),
]

REPRESENTATION_CONFIGS = [
    ("T01 Angle", os.path.join(CONFIG_DIR, "repr", "s2anet_r50_fpn_1x_rsdd_angle.py")),
    ("T02 GWD", os.path.join(CONFIG_DIR, "repr", "s2anet_r50_fpn_1x_rsdd_gwd.py")),
    ("T03 KFIoU", os.path.join(CONFIG_DIR, "repr", "s2anet_r50_fpn_1x_rsdd_kfiou.py")),
    ("T04 GT-candidate BCE-SOBB", os.path.join(CONFIG_DIR, "repr", "s2anet_r50_fpn_1x_rsdd_gt_bce.py")),
    ("T05 risk-aware SOBB", os.path.join(CONFIG_DIR, "repr", "s2anet_r50_fpn_1x_rsdd_sobb.py")),
]


def commands_main():
    return _seeded_group(MAIN_CONFIGS)


def commands_final():
    return _seeded_group(FINAL_CONFIGS)


def commands_ablation():
    return _seeded_group(ABLATION_CONFIGS)


def commands_dsof():
    return _seeded_group(DSOF_CONFIGS)


def commands_assignment():
    return _seeded_group(ASSIGNMENT_CONFIGS)


def commands_representation():
    return _seeded_group(REPRESENTATION_CONFIGS)


def commands_threshold():
    cmds = []
    for ds, cfg in [("SSDD", os.path.join(CONFIG_DIR, "roitransformer_r50_fpn_1x_ssdd.py")),
                    ("RSDD", os.path.join(CONFIG_DIR, "roitransformer_r50_fpn_1x_rsdd.py"))]:
        for thr in [0.05, 0.10, 0.20, 0.30, 0.50]:
            for seed in SEEDS:
                opts = ["model.test_cfg.rcnn.nms.iou_thr={}".format(thr)]
                cmds.append((_eval_cmd(cfg, seed, opts=opts),
                             "Eval {} NMS IoU={} seed={}".format(ds, thr, seed)))
    return cmds


def commands_calibration():
    cmds = []
    for label, cfg in [("R02", ABLATION_CONFIGS[1][1]),
                       ("R04", ABLATION_CONFIGS[3][1]),
                       ("R07", ABLATION_CONFIGS[6][1])]:
        for seed in SEEDS:
            opts = ["model.test_cfg.rcnn.compute_calibration=True"]
            cmds.append((_eval_cmd(cfg, seed, opts=opts),
                         "Eval {} calibration diagnostics seed={}".format(label, seed)))
    return cmds


GROUPS = {
    "main": ("Table XIII/XIV: SSDD and RSDD final models", commands_main),
    "final": ("Train+val final models", commands_final),
    "ablation": ("Table I: Series R scorer ablation", commands_ablation),
    "dsof": ("Table II: Series D DSOF ablation", commands_dsof),
    "assignment": ("Table III: Series A assignment ablation", commands_assignment),
    "representation": ("Table VII: Series T representation transfer on RSDD", commands_representation),
    "threshold": ("Post-hoc NMS threshold sweep", commands_threshold),
    "calibration": ("Calibration diagnostics for R02, R04, R07", commands_calibration),
}


def print_commands(cmds, dry_run=True):
    for cmd, desc in cmds:
        print("\n# {}".format(desc))
        print(" ".join(cmd))
        if not dry_run:
            subprocess.run(cmd, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--group", choices=list(GROUPS.keys()), help="Experiment group")
    parser.add_argument("--all", action="store_true", help="Print all groups")
    parser.add_argument("--list", action="store_true", help="List groups")
    parser.add_argument("--run", action="store_true", help="Execute commands")
    args = parser.parse_args()

    if args.list:
        for key, (desc, _) in GROUPS.items():
            print("{:16s} {}".format(key, desc))
        return
    if args.all:
        for key, (desc, fn) in GROUPS.items():
            print("\n{}".format("=" * 72))
            print("GROUP: {} -- {}".format(key, desc))
            print("=" * 72)
            print_commands(fn(), dry_run=not args.run)
        return
    if args.group:
        desc, fn = GROUPS[args.group]
        print("\n{}".format("=" * 72))
        print("GROUP: {} -- {}".format(args.group, desc))
        print("=" * 72)
        print_commands(fn(), dry_run=not args.run)
        return
    parser.print_help()


if __name__ == "__main__":
    main()
