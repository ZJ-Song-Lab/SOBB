# Series T: standard 5-parameter angular OBB with SmoothL1 loss.
_base_ = "../s2anet_r50_fpn_1x_rsdd.py"
model = dict(
    bbox_head=dict(
        loss_odm_bbox=dict(type='SmoothL1Loss', beta=1.0 / 9.0, loss_weight=1.0),
        train_cfg=dict(
            odm_cfg=dict(
                use_dsof=False,
                use_sala=False,
                consistency_mode='paired_view',
                repr_mode='angle',
                scorer_mode='none',
                lambda_cons=0.0,
                loss_cal_weight=0.0,
                loss_pair_weight=0.0,
                loss_margin_weight=0.0,
                use_scorer=False,
                assigner=dict(
                    _cover_=True,
                    type='ATSSAssignerRbbox',
                    topk=9,
                    iou_calculator=dict(type='BboxOverlaps2D_rotated')),
                bbox_coder=dict(
                    _cover_=True,
                    type='DeltaXYWHABBoxCoder',
                    target_means=(0., 0., 0., 0., 0.),
                    target_stds=(1., 1., 1., 1., 1.)),
                allowed_border=-1,
                pos_weight=-1,
                debug=False)
        )
    )
)
