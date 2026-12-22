seed = 42
_base_ = "roitransformer_r50_fpn_1x_rsdd.py"

dataset = dict(
    train=dict(
        dataset_dir='/path/to/processed_RSDD/trainval_800',
        scene_manifest='results/scene_sensor_slice_map.json',
    ),
    val=dict(
        dataset_dir='/path/to/processed_RSDD/test_800',
        scene_manifest='results/scene_sensor_slice_map.json',
    )
)
