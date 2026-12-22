# Series D03: channel attention on both branches (dual-SE), no SALA.
_base_ = "./r_base_ssdd.py"
model = dict(
    rbbox_head=dict(
        use_dsof=True,
        dsof_mode='dual_se',
        head_mode='decoupled',
    )
)
