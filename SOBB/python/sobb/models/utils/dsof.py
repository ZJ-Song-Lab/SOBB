import jittor as jt
from jittor import nn
from sobb.utils.registry import BRICKS


@BRICKS.register_module()
class DSOF(nn.Module):
    """Decoupled Shape-Orientation Feature (DSOF) routing module.

    The module projects an aligned feature map X into a global scale-aware
    feature F_scale and a local alignment-aware feature F_align (Eqs. 13-16).
    Supported routing modes follow Table II:
      - dsof: global channel attention for scale, local spatial attention for alignment.
      - dual_se: channel attention on both branches.
      - dual_spatial: spatial attention on both branches.
      - swapped: local spatial attention for scale, global channel attention for alignment.
      - none: identity routing for the two-head control.
    """

    def __init__(self, in_channels, reduction=16, kernel_size=7, mode='dsof'):
        super(DSOF, self).__init__()
        self.in_channels = in_channels
        self.mode = mode

        self.gap = nn.AdaptiveAvgPool2d(1)
        self.channel_excitation = nn.Sequential(
            nn.Linear(in_channels, in_channels // reduction),
            nn.ReLU(),
            nn.Linear(in_channels // reduction, in_channels),
            nn.Sigmoid()
        )
        self.spatial_attention = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=kernel_size, padding=kernel_size // 2),
            nn.Sigmoid()
        )

    def _channel_projection(self, x):
        N, C, _, _ = x.shape
        z = self.gap(x).view(N, C)
        weights = self.channel_excitation(z).view(N, C, 1, 1)
        return x * weights

    def _spatial_projection(self, x):
        avg_out = jt.mean(x, dim=1, keepdims=True)
        max_out = jt.max(x, dim=1, keepdims=True)
        spatial_in = jt.concat([avg_out, max_out], dim=1)
        weights = self.spatial_attention(spatial_in)
        return x * weights

    def execute(self, x):
        if self.mode == 'dsof':
            f_scale = self._channel_projection(x)
            f_align = self._spatial_projection(x)
        elif self.mode == 'dual_se':
            f_scale = self._channel_projection(x)
            f_align = self._channel_projection(x)
        elif self.mode == 'dual_spatial':
            f_scale = self._spatial_projection(x)
            f_align = self._spatial_projection(x)
        elif self.mode == 'swapped':
            f_scale = self._spatial_projection(x)
            f_align = self._channel_projection(x)
        elif self.mode == 'none':
            f_scale = x
            f_align = x
        else:
            raise ValueError('Unsupported DSOF mode: {}'.format(self.mode))
        return f_scale, f_align


@BRICKS.register_module()
class CandidateScorer(nn.Module):
    """Shared permutation-equivariant candidate scorer for single-stage heads.

    Implements Eq. (7):
        ell_k = q_phi(F_align, Emb(P_k)),  k in {1, 2},
    where the shared embedding input is (a_k / w, b_k / h, log(w / h), S).
    """

    def __init__(self, feat_channels, emb_dim=64):
        super(CandidateScorer, self).__init__()
        self.feat_channels = feat_channels
        self.emb_dim = emb_dim

        self.emb = nn.Sequential(
            nn.Linear(4, emb_dim),
            nn.ReLU(),
            nn.Linear(emb_dim, emb_dim),
            nn.ReLU(),
        )
        self.q_phi = nn.Sequential(
            nn.Conv2d(feat_channels + emb_dim, feat_channels, 1),
            nn.ReLU(),
            nn.Conv2d(feat_channels, 1, 1),
        )

    def _score_single(self, f_align, cand_norm):
        N, C, H, W = f_align.shape
        flat = cand_norm.reshape(N * H * W, 4)
        emb_k = self.emb(flat)
        emb_k = emb_k.reshape(N, H, W, self.emb_dim)
        emb_k = emb_k.permute(0, 3, 1, 2)
        combined = jt.concat([f_align, emb_k], dim=1)
        return self.q_phi(combined)

    def execute(self, f_align, candidates):
        """Score both candidates with shared weights and embedding.

        f_align: [N, C, H, W]
        candidates: [N, 2, H, W, 4]
        Returns logits: [N, 2, H, W]
        """
        s1 = self._score_single(f_align, candidates[:, 0])
        s2 = self._score_single(f_align, candidates[:, 1])
        return jt.concat([s1, s2], dim=1)


@BRICKS.register_module()
class CandidateScorerFC(nn.Module):
    """Shared permutation-equivariant candidate scorer for two-stage RoI heads."""

    def __init__(self, fc_out_channels, emb_dim=64):
        super(CandidateScorerFC, self).__init__()
        self.fc_out_channels = fc_out_channels
        self.emb_dim = emb_dim

        self.emb = nn.Sequential(
            nn.Linear(4, emb_dim),
            nn.ReLU(),
            nn.Linear(emb_dim, emb_dim),
            nn.ReLU(),
        )
        self.q_phi = nn.Sequential(
            nn.Linear(fc_out_channels + emb_dim, fc_out_channels),
            nn.ReLU(),
            nn.Linear(fc_out_channels, 1),
        )

    def _score_single(self, f_align_flat, cand_norm):
        emb_k = self.emb(cand_norm)
        combined = jt.concat([f_align_flat, emb_k], dim=1)
        return self.q_phi(combined)

    def execute(self, f_align_flat, candidates):
        """Score both candidates with shared weights and embedding.

        f_align_flat: [N, fc_out_channels]
        candidates: [N, 2, 4]
        Returns logits: [N, 2]
        """
        s1 = self._score_single(f_align_flat, candidates[:, 0])
        s2 = self._score_single(f_align_flat, candidates[:, 1])
        return jt.concat([s1, s2], dim=1)
