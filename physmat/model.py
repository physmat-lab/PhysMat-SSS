"""PhysMat20MV3: Geometry-guided 5-channel PBR + subsurface thinness (u) estimator (~20.46M params).

Dual-Licensed under PhysMat-SSS Dual License Agreement (see LICENSE and COMMERCIAL_LICENSE.md).
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _norm2d(channels: int) -> nn.Module:
    return nn.GroupNorm(1, channels, eps=1e-6)


class ConvNeXtBlock(nn.Module):
    def __init__(self, dim: int, expand: int = 4) -> None:
        super().__init__()
        self.dw = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.norm = _norm2d(dim)
        self.pw1 = nn.Conv2d(dim, dim * expand, kernel_size=1)
        self.act = nn.GELU()
        self.pw2 = nn.Conv2d(dim * expand, dim, kernel_size=1)
        self.gamma = nn.Parameter(torch.full((1, dim, 1, 1), 0.2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.gamma * self.pw2(self.act(self.pw1(self.norm(self.dw(x)))))


class PhysMat20MV3(nn.Module):
    """~20M 几何引导型通用万物物理光传输解耦编码器（单图 + 多帧晃光统一权重）。"""

    def __init__(
        self,
        in_ch: int = 8,
        dims: Tuple[int, int, int, int] = (96, 192, 384, 768),
        depths: Tuple[int, int, int, int] = (2, 2, 6, 2),
        fpn_dim: int = 128,
        sem_dim: int = 256,
    ) -> None:
        super().__init__()
        self.in_ch = in_ch
        self.dims = dims
        self.sem_dim = sem_dim

        # High-frequency feature branch (32ch)
        self.fine_stem = nn.Sequential(
            nn.Conv2d(in_ch, 32, kernel_size=3, padding=1),
            _norm2d(32),
            nn.GELU(),
        )
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, dims[0], kernel_size=4, stride=2, padding=1),
            _norm2d(dims[0]),
        )
        self.stages = nn.ModuleList()
        self.downs = nn.ModuleList()
        for i in range(4):
            if i > 0:
                self.downs.append(nn.Sequential(
                    _norm2d(dims[i - 1]),
                    nn.Conv2d(dims[i - 1], dims[i], kernel_size=2, stride=2),
                ))
            else:
                self.downs.append(nn.Identity())
            self.stages.append(nn.Sequential(*[ConvNeXtBlock(dims[i]) for _ in range(depths[i])]))

        # Semantic representation branch (orthogonal channel split)
        self.phys_c = (dims[3] * 2) // 3
        self.sem_c = dims[3] - self.phys_c
        self.sem_norm = nn.LayerNorm(dims[3])
        self.sem_enc = nn.Linear(dims[3], sem_dim)
        self.sem_proj = nn.Sequential(
            nn.Linear(sem_dim, sem_dim * 2, bias=False),
            nn.BatchNorm1d(sem_dim * 2),
            nn.GELU(),
            nn.Linear(sem_dim * 2, sem_dim),
        )

        # === 正交支路 B：多尺度 FPN 物理材质解耦头 ===
        self.lat4 = nn.Conv2d(self.phys_c, fpn_dim, kernel_size=1)
        self.lat3 = nn.Conv2d(dims[2], fpn_dim, kernel_size=1)
        self.lat2 = nn.Conv2d(dims[1], fpn_dim, kernel_size=1)
        self.lat1 = nn.Conv2d(dims[0], fpn_dim, kernel_size=1)
        self.fpn_fuse = nn.Sequential(
            nn.Conv2d(fpn_dim, fpn_dim, kernel_size=3, padding=1, groups=fpn_dim),
            _norm2d(fpn_dim),
            nn.Conv2d(fpn_dim, fpn_dim, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(fpn_dim, fpn_dim // 2, kernel_size=3, padding=1),
            nn.GELU(),
        )
        feat_ch = fpn_dim // 2 + 32  # 96 ch
        self.conf_head = nn.Sequential(
            nn.Conv2d(feat_ch, 32, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(32, 1, kernel_size=1),
        )
        # 11 通道输出：albedo(3) + u_thin(3) + delta_normal(3) + ao(1) + mask_logit(1)
        self.phys_map_head = nn.Sequential(
            nn.Conv2d(feat_ch, 64, kernel_size=3, padding=1),
            _norm2d(64),
            nn.GELU(),
            nn.Conv2d(64, 11, kernel_size=1),
        )
        # 全局光源与球谐环境头：light_dir(3) + roughness(1) + l_rad_rgb(3) + sh_ambient_l1(4x3=12)
        self.global_phys_head = nn.Sequential(
            nn.LayerNorm(self.phys_c),
            nn.Linear(self.phys_c, 128),
            nn.GELU(),
            nn.Linear(128, 19),
        )

    @staticmethod
    def pack_input(img: torch.Tensor, n_geom: torch.Tensor, depth_norm: torch.Tensor, curv: torch.Tensor) -> torch.Tensor:
        x_rgb = (img - 0.5) * 2.0
        x_d = (depth_norm - 0.5) * 2.0
        x_c = (curv - 0.2) * 2.0
        return torch.cat([x_rgb, n_geom, x_d, x_c], dim=1)

    def extract_frame_features(
        self,
        img: torch.Tensor,
        n_geom: torch.Tensor,
        depth_norm: torch.Tensor,
        curv: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        h, w = img.shape[-2:]
        x = self.pack_input(img, n_geom, depth_norm, curv)
        f0 = self.fine_stem(x)
        c1 = self.stages[0](self.stem(x))
        c2 = self.stages[1](self.downs[1](c1))
        c3 = self.stages[2](self.downs[2](c2))
        c4 = self.stages[3](self.downs[3](c3))

        c4_phys = c4[:, :self.phys_c]
        c4_sem = c4[:, self.phys_c:]
        pooled_phys = c4_phys.mean(dim=(2, 3))
        pooled_sem_in = torch.cat([c4_phys.detach().mean(dim=(2, 3)), c4_sem.mean(dim=(2, 3))], dim=1)
        h_sem = self.sem_enc(self.sem_norm(pooled_sem_in))
        z_sem = self.sem_proj(h_sem)

        p4 = self.lat4(c4_phys)
        p3 = self.lat3(c3) + F.interpolate(p4, size=c3.shape[-2:], mode="bilinear", align_corners=False)
        p2 = self.lat2(c2) + F.interpolate(p3, size=c2.shape[-2:], mode="bilinear", align_corners=False)
        p1 = self.lat1(c1) + F.interpolate(p2, size=c1.shape[-2:], mode="bilinear", align_corners=False)
        feat_up = F.interpolate(self.fpn_fuse(p1), size=(h, w), mode="bilinear", align_corners=False)
        phys_feat = torch.cat([feat_up, f0], dim=1)
        conf_logit = self.conf_head(phys_feat)
        return {
            "h_sem": h_sem,
            "z_sem": z_sem,
            "phys_feat": phys_feat,
            "conf_logit": conf_logit,
            "pooled_phys": pooled_phys,
            "n_geom": n_geom,
        }

    def decode_physical_fields(
        self,
        phys_feat: torch.Tensor,
        pooled_phys: torch.Tensor,
        n_geom: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        raw = self.phys_map_head(phys_feat)
        albedo_hat = torch.sigmoid(raw[:, 0:3])
        u_thin_hat = torch.sigmoid(raw[:, 3:6])
        # Bounded residual normal refinement anchored to upstream geometry prior
        delta_n = 0.65 * torch.tanh(raw[:, 6:9])
        n_vec = n_geom + delta_n
        normal_hat = n_vec / torch.sqrt((n_vec * n_vec).sum(dim=1, keepdim=True).clamp_min(1e-8))

        ao_hat = 0.25 + 0.75 * torch.sigmoid(raw[:, 9:10])
        mask_logit = raw[:, 10:11]
        mask_hat = torch.sigmoid(mask_logit)

        g = self.global_phys_head(pooled_phys)
        l_raw = g[:, 0:3]
        light_hat = l_raw / torch.sqrt((l_raw * l_raw).sum(dim=1, keepdim=True).clamp_min(1e-8))
        roughness_hat = 0.08 + 0.65 * torch.sigmoid(g[:, 3:4])
        l_rad_hat = F.softplus(g[:, 4:7] + 1.2) + 0.1
        # SH L1 环境光 [B, 4, 3]：DC 项严格非负，方向项有界
        sh_dc = F.softplus(g[:, 7:10] - 1.2).unsqueeze(1)            # [B, 1, 3]
        sh_dir = 0.4 * torch.tanh(g[:, 10:19]).view(-1, 3, 3) * sh_dc
        sh_l1 = torch.cat([sh_dc, sh_dir], dim=1)                    # [B, 4, 3]

        fg_w = mask_hat.float()
        u_fg_score = (u_thin_hat.float() * fg_w).sum(dim=(1, 2, 3)) / (fg_w.sum(dim=(1, 2, 3)) * 3.0).clamp_min(1.0)
        return {
            "albedo_hat": albedo_hat,
            "u_thin_hat": u_thin_hat,
            "normal_hat": normal_hat,
            "ao_hat": ao_hat,
            "mask_logit": mask_logit,
            "mask_hat": mask_hat,
            "light_hat": light_hat.view(-1, 3, 1, 1),
            "roughness_hat": roughness_hat.view(-1, 1, 1, 1),
            "l_rad_hat": l_rad_hat.view(-1, 3, 1, 1),
            "sh_l1_hat": sh_l1,
            "translucency_score": u_fg_score,
        }

    def forward(self, img: torch.Tensor, n_geom: torch.Tensor, depth_norm: torch.Tensor, curv: torch.Tensor) -> Dict[str, torch.Tensor]:
        f = self.extract_frame_features(img, n_geom, depth_norm, curv)
        out = self.decode_physical_fields(f["phys_feat"], f["pooled_phys"], n_geom)
        out["h_sem"] = f["h_sem"]
        out["z_sem"] = f["z_sem"]
        return out

    def forward_multiview(
        self,
        imgs: List[torch.Tensor],
        n_geoms: List[torch.Tensor],
        depth_norms: List[torch.Tensor],
        curvs: List[torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        feats = [self.extract_frame_features(im, ng, dn, cv) for im, ng, dn, cv in zip(imgs, n_geoms, depth_norms, curvs)]
        w = torch.softmax(torch.stack([f["conf_logit"] for f in feats], dim=0), dim=0)
        fused_pf = (torch.stack([f["phys_feat"] for f in feats], dim=0) * w).sum(dim=0)
        fused_pp = torch.stack([f["pooled_phys"] for f in feats], dim=0).mean(dim=0)
        fused_ng = (torch.stack(n_geoms, dim=0) * w).sum(dim=0)
        fused_ng = fused_ng / fused_ng.norm(dim=1, keepdim=True).clamp_min(1e-8)
        out = self.decode_physical_fields(fused_pf, fused_pp, fused_ng)
        out["h_sem"] = feats[0]["h_sem"]
        out["z_sem"] = feats[0]["z_sem"]
        return out
