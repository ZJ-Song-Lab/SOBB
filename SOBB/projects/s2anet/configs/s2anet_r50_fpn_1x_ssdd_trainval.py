seed = 42
_base_ = "s2anet_r50_fpn_1x_ssdd.py"

dataset = dict(
    train=dict(
        dataset_dir='/path/to/processed_SSDD/trainval_800',
    ),
    val=dict(
        dataset_dir='/path/to/processed_SSDD/val_800',
    )
)
