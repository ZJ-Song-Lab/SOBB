# Series R02: prediction-aligned calibration only, no DSOF or SALA.
_base_ = "./r_base_ssdd.py"
model = dict(
    rbbox_head=dict(
        loss_cal_weight=1.0,
        loss_pair_weight=0.0,
        loss_margin_weight=0.0,
        lambda_cons=0.0,
    )
)
