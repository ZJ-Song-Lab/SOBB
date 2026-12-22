# Series D05: DSOF global-scale and local-alignment routing, no SALA.
_base_ = "./r_base_ssdd.py"
model = dict(
    rbbox_head=dict(
        use_dsof=True,
        dsof_mode='dsof',
        head_mode='decoupled',
    )
)
