"""Progressive image-level and SCTA loss scheduling (Section III-F, Eqs. 13-15)."""

import torch
import torch.nn as nn
import torch.nn.functional as F


STAGE_IMAGE_WEIGHTS = {
    1: {"rec": 5.0, "per": 10.0, "adv": 0.8, "edge": 0.5},
    2: {"rec": 3.0, "per": 8.0, "adv": 1.0, "edge": 1.5},
    3: {"rec": 1.0, "per": 6.0, "adv": 1.5, "edge": 3.0},
}

STAGE_EDGE_WEIGHTS = {
    1: {"detail": 1.0, "multi": 0.0, "ssim": 0.0},
    2: {"detail": 0.6, "multi": 0.4, "ssim": 0.3},
    3: {"detail": 0.3, "multi": 0.7, "ssim": 0.5},
}

SCTA_AUX_WEIGHTS = {
    "coarse": 1.0,
    "select": 0.1,
    "gate": 0.1,
    "cons": 0.01,
}


class ProgressiveEdgeLoss(nn.Module):
    """Stage-weighted edge loss combining Laplacian detail, multiscale structure, and SSIM (Eq. 14)."""

    def __init__(self, stage: int = 1):
        super().__init__()
        self.stage = stage
        kernel = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]]).view(1, 1, 3, 3)
        self.register_buffer("laplacian", kernel)

    def set_stage(self, stage: int) -> None:
        if stage not in STAGE_EDGE_WEIGHTS:
            raise ValueError(f"Expected stage in {{1, 2, 3}}, got {stage}")
        self.stage = stage

    def _edges(self, x: torch.Tensor) -> torch.Tensor:
        gray = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
        return F.conv2d(gray, self.laplacian, padding=1).abs()

    @staticmethod
    def _ssim_loss(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        c1, c2 = 0.01 ** 2, 0.03 ** 2
        mu_x = F.avg_pool2d(x, 3, 1, 1)
        mu_y = F.avg_pool2d(y, 3, 1, 1)
        sig_x = F.avg_pool2d(x * x, 3, 1, 1) - mu_x * mu_x
        sig_y = F.avg_pool2d(y * y, 3, 1, 1) - mu_y * mu_y
        sig_xy = F.avg_pool2d(x * y, 3, 1, 1) - mu_x * mu_y
        ssim = ((2 * mu_x * mu_y + c1) * (2 * sig_xy + c2)) / ((mu_x ** 2 + mu_y ** 2 + c1) * (sig_x + sig_y + c2))
        return 1.0 - ssim.mean()

    def forward(self, pred: torch.Tensor, target: torch.Tensor, extrap_mask: torch.Tensor) -> torch.Tensor:
        w = STAGE_EDGE_WEIGHTS[self.stage]
        l_detail = F.l1_loss(self._edges(pred) * extrap_mask, self._edges(target) * extrap_mask)

        l_multi = torch.zeros((), device=pred.device, dtype=pred.dtype)
        if w["multi"] > 0:
            for scale, sw in ((1.0, 1.0), (0.5, 0.7), (0.25, 0.5)):
                p = pred if scale == 1.0 else F.interpolate(pred, scale_factor=scale, mode="bilinear", align_corners=False)
                t = target if scale == 1.0 else F.interpolate(target, scale_factor=scale, mode="bilinear", align_corners=False)
                m = extrap_mask if scale == 1.0 else F.interpolate(extrap_mask, scale_factor=scale, mode="nearest")
                l_multi = l_multi + sw * F.l1_loss(self._edges(p) * m, self._edges(t) * m)

        l_ssim = self._ssim_loss(pred, target) if w["ssim"] > 0 else torch.zeros((), device=pred.device, dtype=pred.dtype)
        return w["detail"] * l_detail + w["multi"] * l_multi + w["ssim"] * l_ssim
