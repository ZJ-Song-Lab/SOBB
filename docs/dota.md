# DOTA Dataset

## Preparation

Download DOTA from https://captain-whu.github.io/DOTA/ and arrange it as:

```text
$DOTA_PATH$
├── train
│   ├── images
│   └── labelTxt
├── val
│   ├── images
│   └── labelTxt
└── test
    └── images
```

## Preprocessing

Edit `configs/preprocess/dota_preprocess_config.py`:

```python
type = 'DOTA'
source_dataset_path = '/path/to/DOTA'
target_dataset_path = '/path/to/processed_DOTA'

tasks = [
    dict(
        label='trainval',
        config=dict(
            subimage_size=600,
            overlap_size=150,
            multi_scale=[1.0, 1.5],
            horizontal_flip=False,
            vertical_flip=False,
            rotation_angles=[0.0],
        ),
    ),
    dict(
        label='test',
        config=dict(
            subimage_size=600,
            overlap_size=150,
            multi_scale=[1.0],
            horizontal_flip=False,
            vertical_flip=False,
            rotation_angles=[0.0],
        ),
    ),
]
```

`type` supports `DOTA`, `DOTA1_5`, `DOTA2`, and `FAIR`. Run from the inner `SOBB/` directory:

```shell
cd SOBB
python tools/preprocess.py --config-file configs/preprocess/dota_preprocess_config.py
```

## Postprocessing

`Runner.test()` merges per-subimage results and writes the submission archive to `submit_zips/`.
