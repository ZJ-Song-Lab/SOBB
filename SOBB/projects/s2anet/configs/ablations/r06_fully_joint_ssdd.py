# Series R06: fully joint risk-aware scorer, no DSOF or SALA.
_base_ = "./r_base_ssdd.py"
model = dict(
    rbbox_head=dict(
        scorer_mode='fully_joint',
        loss_cal_weight=1.0,
        loss_pair_weight=1.0,
        loss_margin_weight=1.0,
        lambda_cons=0.0,
    )
)
