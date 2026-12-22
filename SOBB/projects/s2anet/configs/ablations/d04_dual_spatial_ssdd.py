# Series D04: spatial attention on both branches, no SALA.
_base_ = "./r_base_ssdd.py"
model = dict(
    rbbox_head=dict(
        use_dsof=True,
        dsof_mode='dual_spatial',
        head_mode='decoupled',
    )
)
