# Series D06: swapped DSOF routing, no SALA.
_base_ = "./r_base_ssdd.py"
model = dict(
    rbbox_head=dict(
        use_dsof=True,
        dsof_mode='swapped',
        head_mode='decoupled',
    )
)
