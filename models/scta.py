"""Structure-Conditioned Texture Attention (SCTA).

Reference implementation of Section III-D (Eqs. 6-10) in:
"CLP-OPaint+: Layout to Brushwork via Structure-Guided Self-Reference Outpainting
for Chinese Landscape Paintings" (IEEE TMM Fast Track).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class StructureConditionedTextureAttention(nn.Module):
    """Final-block SCTA module coupling coarse RGB layout feedback with
    confidence-gated self-reference brushwork retrieval from the visible crop.
    """

    def __init__(
        self,
        dim: int = 1024,
        struct_desc_dim: int = 64,
        tex_val_dim: int = 32,
        coarse_patch: int = 4,
        tau: float = 0.1,
        alpha: float = 0.1,
    ):
        super().__init__()
        self.dim = dim
        self.coarse_patch = coarse_patch
        self.tau = tau
        self.alpha = alpha

        # 1) Coarse Structure Feedback (Eqs. 6-7)
        self.structure_head = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim // 2),
            nn.GELU(),
            nn.Linear(dim // 2, 3 * coarse_patch * coarse_patch),
        )
        self.structure_encoder = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(64, dim, kernel_size=coarse_patch, stride=coarse_patch),
        )

        # 2) Self-Reference Texture Retrieval (Eq. 8)
        self.qk_encoder = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(32, struct_desc_dim, kernel_size=coarse_patch, stride=coarse_patch),
        )
        self.texture_encoder = nn.Sequential(
            nn.Conv2d(6, 64, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(64, tex_val_dim, kernel_size=4, stride=4),
        )

        # 3) Confidence-Gated Feature Modulation (Eqs. 9-10)
        self.mod_params = nn.Linear(struct_desc_dim, tex_val_dim * 2)
        self.tex_proj = nn.Linear(tex_val_dim * coarse_patch * coarse_patch, dim)
        self.support_gate = nn.Sequential(
            nn.Linear(struct_desc_dim + dim + 5, 128),
            nn.GELU(),
            nn.Linear(128, 2),
        )

    @staticmethod
    def _safe_logit(x: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
        x = x.clamp(eps, 1.0 - eps)
        return torch.log(x / (1.0 - x))

    def forward(
        self,
        h_s: torch.Tensor,
        h_t: torch.Tensor,
        visible_img: torch.Tensor,
        visible_mask_2d: torch.Tensor,
        nearest_boundary_coarse: torch.Tensor,
        grid_size: tuple[int, int],
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """
        Args:
            h_s, h_t: (B, N, C) structure and texture branch tokens in decoder block 4.
            visible_img: (B, 3, h_v, w_v) visible RGB crop in [0, 1].
            visible_mask_2d: (H, W) bool mask (True = visible, False = extrapolated).
            nearest_boundary_coarse: (B, N_o, 3, 4, 4) nearest visible coarse RGB blocks.
            grid_size: (H, W) token grid dimensions.
        Returns:
            h_s_plus, h_t_plus: refined structure and texture tokens.
            aux: dict containing coarse layout S, attention matrix A, and Local gate g.
        """
        b, n, c = h_s.shape
        h_g, w_g = grid_size
        cp = self.coarse_patch
        device = h_s.device

        flat_v = visible_mask_2d.reshape(-1).to(device)
        flat_o = ~flat_v

        # Visible coarse RGB map S_v (4x-downsampled low-frequency layout)
        low_pass = F.avg_pool2d(visible_img, kernel_size=4, stride=4)
        vis_blocks = low_pass.unfold(2, cp, cp).unfold(3, cp, cp)  # (B, 3, hv', wv', cp, cp)
        vis_blocks = vis_blocks.permute(0, 2, 3, 1, 4, 5).reshape(b, -1, 3, cp, cp)

        # Eq. (6): Additive logit-domain correction relative to nearest boundary block
        delta_logit = self.structure_head(h_s[:, flat_o]).reshape(b, -1, 3, cp, cp)
        s_hat_o = torch.sigmoid(delta_logit + self._safe_logit(nearest_boundary_coarse))

        # Assemble full coarse layout S on the 2D token grid
        s_blocks = torch.zeros(b, n, 3, cp, cp, device=device, dtype=h_s.dtype)
        s_blocks[:, flat_v] = vis_blocks
        s_blocks[:, flat_o] = s_hat_o
        s_map = s_blocks.reshape(b, h_g, w_g, 3, cp, cp).permute(0, 3, 1, 4, 2, 5).reshape(b, 3, h_g * cp, w_g * cp)

        # Eq. (7): Masked structural residual feedback
        delta_s = self.structure_encoder(s_map).flatten(2).transpose(1, 2)
        m_o = flat_o.to(h_s.dtype).view(1, n, 1)
        h_s_plus = h_s + m_o * delta_s

        # Eq. (8): Structure-guided soft texture retrieval
        q = self.qk_encoder(s_hat_o.reshape(-1, 3, cp, cp)).reshape(b, -1, 64)
        k = self.qk_encoder(vis_blocks.reshape(-1, 3, cp, cp)).reshape(b, -1, 64)
        q_norm = F.normalize(q, dim=-1)
        k_norm = F.normalize(k, dim=-1)

        # Visible RGB patches + high-frequency residuals -> local values V_j (32 x 4 x 4)
        up_low = F.interpolate(low_pass, size=visible_img.shape[-2:], mode="bilinear", align_corners=False)
        hf_resid = visible_img - up_low
        tex_feat = self.texture_encoder(torch.cat([visible_img, hf_resid], dim=1))
        v_vals = tex_feat.unfold(2, cp, cp).unfold(3, cp, cp)
        v_vals = v_vals.permute(0, 2, 3, 1, 4, 5).reshape(b, -1, 32, cp, cp)

        sim = torch.bmm(q_norm, k_norm.transpose(1, 2))
        attn = F.softmax(sim / self.tau, dim=-1)
        r_i = torch.einsum("bij,bjchw->bichw", attn, v_vals)

        # Eq. (9): Bounded channel-wise affine modulation (alpha = 0.1)
        gamma, beta = self.mod_params(q).chunk(2, dim=-1)
        gamma = gamma.unsqueeze(-1).unsqueeze(-1)
        beta = beta.unsqueeze(-1).unsqueeze(-1)
        r_tilde = (1.0 + self.alpha * torch.tanh(gamma)) * r_i + self.alpha * torch.tanh(beta)
        delta_t = self.tex_proj(r_tilde.flatten(2))

        # Eq. (10): Confidence-aware Base/Local support gate
        max_sim = sim.max(dim=-1, keepdim=True).values
        entropy = -(attn * (attn.clamp_min(1e-8)).log()).sum(dim=-1, keepdim=True)
        matched_k = torch.bmm(attn, k_norm)
        struct_disc = (q_norm - matched_k).norm(dim=-1, keepdim=True)
        detail_mag = r_i.flatten(2).norm(dim=-1, keepdim=True)
        detail_std = r_i.flatten(2).std(dim=-1, keepdim=True)
        stats = torch.cat([max_sim, entropy, struct_disc, detail_mag, detail_std], dim=-1)

        gate_logits = self.support_gate(torch.cat([q, h_t[:, flat_o], stats], dim=-1))
        g_local = F.softmax(gate_logits, dim=-1)[..., 1:2]

        h_t_plus = h_t.clone()
        h_t_plus[:, flat_o] = h_t[:, flat_o] + g_local * delta_t

        return h_s_plus, h_t_plus, {"coarse_layout": s_map, "attention": attn, "gate_local": g_local}
