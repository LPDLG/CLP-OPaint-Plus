"""Large-Kernel Query Expansion (LKQE) and Large-Kernel Spatial-Channel Attention (LSCA).

Reference implementation of Section III-B (Eqs. 1-3) in:
"CLP-OPaint+: Layout to Brushwork via Structure-Guided Self-Reference Outpainting
for Chinese Landscape Paintings" (IEEE TMM Fast Track, extending ICME 2026 CLP-OPaint).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import DeformConv2d, deform_conv2d


class DeformConv(DeformConv2d):
    """Modulated deformable convolution for boundary-adaptive query alignment."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3, stride: int = 1, padding: int = 1):
        super().__init__(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding)
        self.offset_mask = nn.Conv2d(in_channels, 3 * kernel_size * kernel_size, kernel_size, stride, padding)
        nn.init.zeros_(self.offset_mask.weight)
        nn.init.zeros_(self.offset_mask.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        o1, o2, mask = torch.chunk(self.offset_mask(x), 3, dim=1)
        offset = torch.cat((o1, o2), dim=1)
        return deform_conv2d(x, offset, self.weight, self.bias, self.stride, self.padding, self.dilation, torch.sigmoid(mask))


class DepthwiseSeparableConv(nn.Module):
    """Depthwise separable convolution with configurable large kernel size (default 7x7)."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 7):
        super().__init__()
        self.dw = nn.Conv2d(in_channels, in_channels, kernel_size, padding=kernel_size // 2, groups=in_channels)
        self.pw = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pw(self.dw(x))


class LSCA(nn.Module):
    """Large-Kernel Spatial-Channel Attention (Eqs. 2-3).

    Stage 1: Multiscale pyramid pooling (1x1, 2x2, 4x4) + two 7x7 DSCs with SiLU gating.
    Stage 2: Spatial max/avg pooling + 3x3 conv + P_max shortcut + residual to F_0.
    """

    def __init__(self, dim: int = 1024, kernel_size: int = 7):
        super().__init__()
        self.dsc1 = DepthwiseSeparableConv(dim * 3, dim, kernel_size=kernel_size)
        self.act = nn.SiLU(inplace=True)
        self.dsc2 = DepthwiseSeparableConv(dim, dim, kernel_size=kernel_size)
        self.spatial_conv = nn.Conv2d(2, 1, kernel_size=3, padding=1)

    def forward(self, f0: torch.Tensor) -> torch.Tensor:
        h, w = f0.shape[-2:]
        pooled = [
            F.interpolate(F.adaptive_avg_pool2d(f0, r), size=(h, w), mode="bilinear", align_corners=False)
            for r in (1, 2, 4)
        ]
        u = torch.cat(pooled, dim=1)
        gate1 = torch.sigmoid(self.dsc2(self.act(self.dsc1(u))))
        f1 = f0 * gate1

        p_max = f1.max(dim=1, keepdim=True).values
        p_avg = f1.mean(dim=1, keepdim=True)
        m_s = torch.sigmoid(self.spatial_conv(torch.cat([p_max, p_avg], dim=1)) + p_max)
        return f0 + f1 * m_s


class LargeKernelQueryExpansion(nn.Module):
    """LKQE module: boundary-conditioned query initialization + DConv + LSCA (Eqs. 1-3)."""

    def __init__(self, dim: int = 1024, noise_dim: int = 128, kernel_size: int = 7):
        super().__init__()
        self.noise_dim = noise_dim
        self.query_mlp = nn.Sequential(
            nn.Linear(dim + noise_dim, dim),
            nn.LayerNorm(dim),
            nn.SiLU(inplace=True),
            nn.Linear(dim, dim),
        )
        self.dconv = DeformConv(dim, dim, kernel_size=3, padding=1)
        self.lsca = LSCA(dim=dim, kernel_size=kernel_size)
        self.norm = nn.LayerNorm(dim)

    def forward(
        self,
        visible_tokens: torch.Tensor,
        visible_mask_2d: torch.Tensor,
        grid_size: tuple[int, int],
    ) -> torch.Tensor:
        """
        Args:
            visible_tokens: (B, N_v, C) encoded visible patch tokens E.
            visible_mask_2d: (H, W) bool tensor where True marks visible token positions.
            grid_size: (H, W) spatial token grid of the active progressive stage.
        Returns:
            x0: (B, H*W, C) normalized initial query sequence entering the dual-branch decoder.
        """
        b, _, c = visible_tokens.shape
        h, w = grid_size
        device = visible_tokens.device

        # Pooled boundary context aligned with extrapolated positions
        boundary_ctx = visible_tokens.mean(dim=1, keepdim=True).expand(b, h * w, c)
        z = torch.randn(b, h * w, self.noise_dim, device=device, dtype=visible_tokens.dtype)
        extrap_tokens = self.query_mlp(torch.cat([boundary_ctx, z], dim=-1))

        # Assemble visible and extrapolated tokens on a common 2D grid (Eq. 1)
        flat_mask = visible_mask_2d.reshape(-1).to(device)
        grid_tokens = extrap_tokens.clone()
        grid_tokens[:, flat_mask] = visible_tokens

        f_init = grid_tokens.transpose(1, 2).reshape(b, c, h, w)
        f0 = f_init + self.dconv(f_init)
        f_out = self.lsca(f0)
        return self.norm(f_out.flatten(2).transpose(1, 2))
