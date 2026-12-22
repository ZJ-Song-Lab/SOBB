# Configuration Usage

SOBB uses Python and YAML configuration files through `sobb.config`.

## Basic Usage

```yaml
# cfg.yaml
exp_name: resnet
model:
  type: Resnet50
  return_stages: [layer1, layer2, layer3, layer4]
  pretrained: True
```

```python
from sobb.config import init_cfg, get_cfg, save_cfg, print_cfg

init_cfg('cfg.yaml')
cfg = get_cfg()
print(cfg.exp_name)
save_cfg('output.yaml')
print_cfg()
```

## Python Configuration Files

```python
# cfg.py
import os

exp_id = 1
output_path = 'experiments'
root_path = os.path.join(output_path, str(exp_id))
log_path = os.path.join(root_path, 'logs')

gpus = [0, 1, 2, 3]
n_gpus = len(gpus)
batch_size = 16
base_lr = batch_size * 0.001

model = {
    'type': 'Resnet50',
    'return_stages': ['layer1', 'layer2', 'layer3', 'layer4'],
    'pretrained': True,
}
```

## Inheritance

`_base_` loads one or more base configurations. Later entries override earlier entries; the final file overrides all bases.

```yaml
# base1.yaml
model:
  type: Resnet50
  return_stages: [layer1, layer2, layer3, layer4]
  pretrained: True

# base2.yaml
model:
  type: Resnet101

# cfg.yaml
_base_: [base1.yaml, base2.yaml]
model:
  pretrained: False
```

## Full Attribute Override

Set `_cover_: True` on a nested dictionary to replace the inherited dictionary completely.

```yaml
# base.yaml
dataset:
  type: COCODataset
  root: /data/coco/images/train2017
  num_workers: 4

# cfg.yaml
_base_: [base.yaml]
dataset:
  _cover_: True
  type: MyDataset
```

`_base_` and `_cover_` are supported in both YAML and Python configuration files. In a multi-base list, `_cover_` applies only to inheritance from base files into the final file.
