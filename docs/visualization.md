# Visualization

## Test-Set Detection Images

Set `resume_path` in the configuration file to the checkpoint path, or pass `--checkpoint`.

```shell
python tools/run_net.py --config-file projects/s2anet/configs/roitransformer_r50_fpn_1x_ssdd.py --task test --checkpoint latest
python tools/run_net.py --config-file projects/s2anet/configs/roitransformer_r50_fpn_1x_ssdd.py --task vis_test --checkpoint latest --save_dir output/images
```

## Ground-Truth Annotations

```python
import sobb.config  # initializes the runtime environment
from sobb.utils.visualization import visualize_dota_ground_truth
from sobb.config.constant import DOTA1_CLASSES

visualize_dota_ground_truth(
    '/path/to/DOTA/train',
    DOTA1_CLASSES,
    'output/gt_images',
)
```

## DOTA Results

```python
from sobb.utils.visualization import visualize_dota

visualize_dota(
    '/path/to/after_nms',
    '/path/to/DOTA/test/images',
    'output/dota_images',
)
```

## Custom Drawing

`sobb.utils.visualization.visualize_results` and `sobb.utils.draw.draw_bboxes` accept:

```python
draw_bboxes(
    img,
    bboxes,
    labels=None,
    scores=None,
    class_names=None,
    score_thr=0,
    colors='green',
    thickness=1,
    with_text=True,
    font_size=10,
    out_file=None,
)
```

`bboxes` has shape `[n, m]`: `m=4` for `(x1, y1, x2, y2)`, `m=5` for `(cx, cy, w, h, angle)`, and `m=8` for a four-vertex polygon.
