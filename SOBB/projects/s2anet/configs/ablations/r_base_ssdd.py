# Shared SSDD two-stage configuration for risk-aware scoring ablations.
# Original ATSS assignment, shared scorer without DSOF or SALA.
_base_ = "../roitransformer_r50_fpn_1x_ssdd.py"
model = dict(
    rbbox_head=dict(
        use_dsof=False,
        dsof_mode='none',
        use_scorer=True,
        use_sala=False,
        consistency_mode='paired_view',
        repr_mode='sobb',
        scorer_mode='scorer_only',
        lambda_cons=0.0,
        loss_cal_weight=1.0,
        loss_pair_weight=1.0,
        loss_margin_weight=1.0,
        tau_q=0.10,
        tau_s=1.0,
        eta=0.05,
        mu=1.0,
    ),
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
                    type='ATSSAssignerRbbox',
                    topk=9,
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
