# Series D02: two independent regression heads, no attention, no SALA.
_base_ = "./r_base_ssdd.py"
model = dict(
    rbbox_head=dict(
        use_dsof=False,
        dsof_mode='none',
        head_mode='decoupled',
    )
)
