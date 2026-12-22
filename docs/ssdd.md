# SSDD and SSDD+ Dataset

## Preparation

Download SSDD from https://github.com/TianwenZhang0825/Official-SSDD and extract it to `$SSDD_PATH$`.

```text
$SSDD_PATH$
└── Official-SSDD-OPEN
    ├── BBox_SSDD/voc_style
    │   ├── JPEGImages_train
    │   ├── JPEGImages_test
    │   ├── Annotations_train
    │   └── Annotations_test
    └── RBox_SSDD/voc_style
        ├── JPEGImages_train
        ├── JPEGImages_test
        ├── Annotations_train
        └── Annotations_test
```

SOBB uses the four image and annotation folders of `RBox_SSDD/voc_style`.

## Preprocessing

Edit `configs/preprocess/ssdd_preprocess_config.py` or `configs/preprocess/ssdd_plus_preprocess_config.py`:

```python
type = 'SSDD+'
resize = 800
source_dataset_path = '/path/to/Official-SSDD-OPEN/RBox_SSDD/voc_style'
target_dataset_path = '/path/to/processed_SSDD_plus/'
convert_tasks = ['test', 'train']
```

Run from the inner `SOBB/` directory:

```shell
cd SOBB
python tools/preprocess.py --config-file configs/preprocess/ssdd_plus_preprocess_config.py
```

Set the processed dataset paths in the model configuration, for example `projects/s2anet/configs/s2anet_r50_fpn_1x_ssdd.py` or `projects/s2anet/configs/s2anet_r50_fpn_1x_ssdd_plus.py`. The SSDD test split is used as the validation split.

## Evaluation

`Runner.val()` computes SSDD/SSDD+ mAP50, mAP75, and mAP50:95.
