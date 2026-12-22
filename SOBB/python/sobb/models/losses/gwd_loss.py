"""Gaussian Wasserstein Distance loss for oriented bounding boxes.

Reference: Yang et al., "Rethinking Rotated Object Detection with Gaussian
Wasserstein Distance Loss", ICML 2021.
"""
import jittor as jt
from jittor import nn
from ..registry import LOSSES


@LOSSES.register_module()
class GWDLoss(nn.Module):
    """GWD regression loss for 5-parameter OBB (x, y, w, h, angle)."""

    def __init__(self, loss_weight=1.0, tau=1.0):
        super(GWDLoss, self).__init__()
        self.loss_weight = loss_weight
        self.tau = tau

    def execute(self, pred, target, weight=None, avg_factor=None):
        pred = pred.reshape(-1, 5)
        target = target.reshape(-1, 5)

        def _gaussian(obb):
            x, y = obb[:, 0], obb[:, 1]
            w = jt.clamp(obb[:, 2], min_v=1e-3)
            h = jt.clamp(obb[:, 3], min_v=1e-3)
            a = obb[:, 4]
            c, s = jt.cos(a), jt.sin(a)
            w2 = w * w / 12.0
            h2 = h * h / 12.0
            s11 = c * c * w2 + s * s * h2
            s22 = s * s * w2 + c * c * h2
            s12 = c * s * (w2 - h2)
            det = w2 * h2
            return x, y, s11, s22, s12, det

        x1, y1, a11, a22, a12, det1 = _gaussian(pred)
        x2, y2, b11, b22, b12, det2 = _gaussian(target)
        center_dist = (x1 - x2) ** 2 + (y1 - y2) ** 2
        tr_prod = a11 * b11 + a22 * b22 + 2.0 * a12 * b12
        det_cross = det1 * det2
        tr_sqrt = jt.sqrt(jt.maximum(tr_prod + 2.0 * jt.sqrt(jt.maximum(det_cross, 0.0)), 0.0))
        w2_dist = center_dist + a11 + a22 + b11 + b22 - 2.0 * tr_sqrt
        w2_dist = jt.maximum(w2_dist, 0.0)
        loss = 1.0 - 1.0 / (self.tau + jt.sqrt(w2_dist + 1e-6))
        if weight is not None:
            loss = loss * weight.reshape(-1)
        if avg_factor is not None:
            loss = loss.sum() / max(avg_factor, 1.0)
        else:
            loss = loss.mean()
        return loss * self.loss_weight
