# Series R07: risk-aware scorer with candidate-set consistency lambda=0.1, no DSOF or SALA.
_base_ = "./r_base_ssdd.py"
model = dict(
    rbbox_head=dict(
        loss_cal_weight=1.0,
        loss_pair_weight=1.0,
        loss_margin_weight=1.0,
        lambda_cons=0.1,
    )
)
