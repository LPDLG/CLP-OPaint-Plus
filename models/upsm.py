"""U-Net Patch Smoothing Module (UPSM).

Reference implementation of Section III-E (Eqs. 11-12) in:
"CLP-OPaint+: Layout to Brushwork via Structure-Guided Self-Reference Outpainting
for Chinese Landscape Paintings" (IEEE TMM Fast Track).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class LightweightUNet(nn.Module):
    """Lightweight 4-scale U-Net refinement network for UPSM."""

    def __init__(self, in_channels: int = 3, out_channels: int = 3, base_channels: int = 32):
        super().__init__()
        self.enc1 = self._block(in_channels, base_channels)
        self.enc2 = self._block(base_channels, base_channels * 2)
        self.enc3 = self._block(base_channels * 2, base_channels * 4)
        self.bottleneck = self._block(base_channels * 4, base_channels * 8)

        self.up3 = nn.ConvTranspose2d(base_channels * 8, base_channels * 4, kernel_size=2, stride=2)
        self.dec3 = self._block(base_channels * 8, base_channels * 4)
        self.up2 = nn.ConvTranspose2d(base_channels * 4, base_channels * 2, kernel_size=2, stride=2)
        self.dec2 = self._block(base_channels * 4, base_channels * 2)
        self.up1 = nn.ConvTranspose2d(base_channels * 2, base_channels, kernel_size=2, stride=2)
        self.dec1 = self._block(base_channels * 2, base_channels)
        self.head = nn.Conv2d(base_channels, out_channels, kernel_size=1)

    @staticmethod
    def _block(in_ch: int, out_ch: int) -> nn.Sequential:
        return nn.Sequential(nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1), nn.ReLU(inplace=True))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(F.max_pool2d(e1, 2))
        e3 = self.enc3(F.max_pool2d(e2, 2))
        b = self.bottleneck(F.max_pool2d(e3, 2))
        d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.head(d1)


class UNetPatchSmoothingModule(nn.Module):
    """Overlapping transposed-convolution patch projection + U-Net refinement
    + exact visible-pixel restoration and outer buffer trimming (Eqs. 11-12).
    """

    def __init__(self, embed_dim: int = 1024, out_chans: int = 3, patch_size: int = 16, overlap: int = 8):
        super().__init__()
        self.patch_size = patch_size
        self.kernel_size = patch_size + overlap * 2  # 32
        self.padding = overlap                       # 8
        self.proj = nn.ConvTranspose2d(
            embed_dim, out_chans, kernel_size=self.kernel_size, stride=patch_size, padding=self.padding, bias=False
        )
        self.unet = LightweightUNet(out_chans, out_chans, base_channels=32)

    def forward(
        self,
        tokens: torch.Tensor,
        grid_size: tuple[int, int],
        visible_canvas: torch.Tensor,
        visible_pixel_mask: torch.Tensor,
        trim_border: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            tokens: (B, H*W, C) decoded token sequence.
            grid_size: (H, W) token grid resolution.
            visible_canvas: (B, 3, H*P, W*P) visible crop embedded in the internal canvas.
            visible_pixel_mask: (B, 1, H*P, W*P) binary mask M_v (1 = visible, 0 = extrapolated).
            trim_border: outer buffer width b to trim (set b = P = 16 in Stage 3).
        Returns:
            i_out: delivered output image after exact input restoration and buffer trimming.
            i_int: internal reconstruction before trimming.
        """
        b, _, c = tokens.shape
        h_g, w_g = grid_size
        feat = tokens.transpose(1, 2).reshape(b, c, h_g, w_g)

        # Eq. (11): Average overlapping patch projections
        ones = torch.ones((1, 1, h_g, w_g), device=tokens.device, dtype=tokens.dtype)
        support_weight = torch.ones((1, 1, self.kernel_size, self.kernel_size), device=tokens.device, dtype=tokens.dtype)
        overlap_count = F.conv_transpose2d(ones, support_weight, stride=self.patch_size, padding=self.padding).clamp_min(1.0)
        blended = self.proj(feat) / overlap_count

        i_int = self.unet(blended)

        # Eq. (12): Restore visible pixels exactly and trim outer buffer b
        restored = visible_pixel_mask * visible_canvas + (1.0 - visible_pixel_mask) * i_int
        if trim_border > 0:
            i_out = restored[:, :, trim_border:-trim_border, trim_border:-trim_border]
        else:
            i_out = restored
        return i_out, i_int
