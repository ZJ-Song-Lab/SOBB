# Series A05: SALA with 5-epoch beta warm-up from epoch 5, risk-aware scorer, no DSOF.
_base_ = "./r_base_ssdd.py"
model = dict(
    rbbox_head=dict(use_sala=True),
    train_cfg=dict(
        rcnn=[
            dict(
                assigner=dict(
                    type='MaxIoUAssigner',
                    pos_iou_thr=0.5,
                    neg_iou_thr=0.4,
                    min_pos_iou=0,
                    ignore_iof_thr=-1,
                    iou_calculator=dict(type='BboxOverlaps2D')),
                sampler=dict(
                    type='RandomSampler',
                    num=512,
                    pos_fraction=0.25,
                    neg_pos_ub=-1,
                    add_gt_as_proposals=True),
                bbox_coder=dict(
                    type='DeltaXYWHRBBoxCoder',
                    target_means=(0., 0., 0., 0., 0.),
                    target_stds=(1., 1., 1., 1., 1.)),
                allowed_border=-1,
                pos_weight=-1,
                debug=False),
            dict(
                assigner=dict(
                    type='SALAAssigner',
                    topk=9,
                    alpha=1.0,
                    beta=1.0,
                    warmup=True,
                    warmup_start=5,
                    warmup_epochs=5,
                    iou_calculator=dict(type='BboxOverlaps2D_rotated')),
                sampler=dict(
                    type='RandomSampler',
                    num=512,
                    pos_fraction=0.25,
                    neg_pos_ub=-1,
                    add_gt_as_proposals=True),
                bbox_coder=dict(
                    type='SOBBBBoxCoder',
                    target_means=(0., 0., 0., 0.),
                    target_stds=(1., 1., 1., 1.)),
                allowed_border=-1,
                pos_weight=-1,
                debug=False)
        ]
    )
)
