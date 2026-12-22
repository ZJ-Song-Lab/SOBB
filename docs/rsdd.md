# RSDD Dataset

## Preprocessing

Edit `configs/preprocess/rsdd_preprocess_config.py`:

```python
type = 'RSDD'
resize = 800
source_dataset_path = '/path/to/RSDD'
target_dataset_path = '/path/to/processed_RSDD/'
convert_tasks = ['test', 'train']
```

Run from the inner `SOBB/` directory:

```shell
cd SOBB
python tools/preprocess.py --config-file configs/preprocess/rsdd_preprocess_config.py
```

Set the processed dataset paths in `projects/s2anet/configs/s2anet_r50_fpn_1x_rsdd.py` for the single-stage model and `projects/s2anet/configs/roitransformer_r50_fpn_1x_rsdd.py` for the two-stage model.

## Evaluation

`Runner.val()` computes RSDD mAP50, mAP75, and mAP50:95.
