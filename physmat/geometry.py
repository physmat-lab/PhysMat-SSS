"""PhysMat-SSS 可插拔 3D 几何前端（支持微软开源 MoGe-2 自动加速，亦支持零网络轻量梯度法线回退）。

Dual-Licensed under PhysMat-SSS Strict Dual License (Personal/Academic Free; Enterprise Commercial License Required).
"""
from __future__ import annotations

import os
import pathlib
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class FallbackNormalFrontend(nn.Module):
    """零下载轻量回退前端：当离线/纯 CPU 未安装 MoGe-2 时，从图像亮度与边缘平滑构造安全 3D 先验。"""

    def __init__(self, device: str = "cpu") -> None:
        super().__init__()
        self.device_t = torch.device(device)

    @torch.no_grad()
    def infer_geometry(self, img_bchw: torch.Tensor, resolution_level: int = 4) -> Dict[str, torch.Tensor]:
        x = img_bchw.to(self.device_t, dtype=torch.float32).clamp(0.0, 1.0)
        B, _, H, W = x.shape
        luma = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
        sm = F.avg_pool2d(F.pad(luma, (2, 2, 2, 2), mode="replicate"), 5, stride=1)
        gx = F.pad(sm[:, :, :, 1:] - sm[:, :, :, :-1], (0, 1, 0, 0))
        gy = F.pad(sm[:, :, 1:, :] - sm[:, :, :-1, :], (0, 0, 0, 1))
        n = torch.cat([-1.5 * gx, 1.5 * gy, torch.ones_like(gx)], dim=1)
        n = n / n.norm(dim=1, keepdim=True).clamp_min(1e-8)
        d_norm = (1.0 - sm).clamp(0.0, 1.0)
        curv = (gx.abs() + gy.abs()).clamp(0.0, 1.0)
        return {"normal": n, "depth_norm": d_norm, "geom_mask": torch.ones(B, 1, H, W, device=self.device_t), "curv": curv}


class MoGe2GeometryFrontend(nn.Module):
    """可选微软开源 MoGe-2 ViT-B Normal 开放世界 3D 几何基座（MIT 协议，输出统一右手相机系 +x右 +y上 +z朝相机）。"""

    def __init__(
        self,
        model_id: str = "microsoft/moge-2-vitb-normal",
        device: str = "cuda",
        cache_dir: Optional[str | pathlib.Path] = None,
    ) -> None:
        super().__init__()
        if cache_dir is not None:
            cp = pathlib.Path(cache_dir)
            cp.mkdir(parents=True, exist_ok=True)
            os.environ.setdefault("HF_HOME", str(cp))
            os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(cp / "hub"))
        from moge.model.v2 import MoGeModel

        self.model_id = model_id
        self.device_t = torch.device(device)
        self.model = MoGeModel.from_pretrained(model_id).to(self.device_t).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def infer_geometry(self, img_bchw: torch.Tensor, resolution_level: int = 4) -> Dict[str, torch.Tensor]:
        B, _, H, W = img_bchw.shape
        x = img_bchw.to(self.device_t, dtype=torch.float32).clamp(0.0, 1.0)
        normals_list, depths_list, masks_list, curv_list = [], [], [], []
        for i in range(B):
            out = self.model.infer(x[i], resolution_level=resolution_level, use_fp16=(self.device_t.type == "cuda"))
            n_cv = out["normal"].float()
            # OpenCV (+x右, +y下, +z远) -> OpenGL/Blender 右手相机系 (+x右, +y上, +z朝相机)
            n_gl = torch.stack([n_cv[..., 0], -n_cv[..., 1], -n_cv[..., 2]], dim=0)
            n_gl = n_gl / torch.sqrt((n_gl * n_gl).sum(dim=0, keepdim=True).clamp_min(1e-8))

            d = out["depth"].float()
            mk = out["mask"].float()
            valid_d = d[torch.isfinite(d) & (mk > 0.5)]
            if valid_d.numel() > 16:
                d_lo = torch.quantile(valid_d, 0.05)
                d_hi = torch.quantile(valid_d, 0.95).clamp_min(d_lo + 1e-4)
                d_norm = ((d - d_lo) / (d_hi - d_lo)).clamp(0.0, 1.0)
                d_norm = torch.where(torch.isfinite(d), d_norm, torch.ones_like(d_norm))
            else:
                d_norm = torch.zeros_like(d)

            dnx = F.pad(n_gl[0:1, :, 1:] - n_gl[0:1, :, :-1], (0, 1, 0, 0))
            dny = F.pad(n_gl[1:2, 1:, :] - n_gl[1:2, :-1, :], (0, 0, 0, 1))
            curv = (dnx.abs() + dny.abs()).clamp(0.0, 1.0)
            normals_list.append(n_gl)
            depths_list.append(d_norm.unsqueeze(0))
            masks_list.append(mk.unsqueeze(0))
            curv_list.append(curv)

        n_t = torch.stack(normals_list, dim=0)
        d_t = torch.stack(depths_list, dim=0)
        m_t = torch.stack(masks_list, dim=0)
        c_t = torch.stack(curv_list, dim=0)
        if n_t.shape[-2:] != (H, W):
            n_t = F.interpolate(n_t, size=(H, W), mode="bilinear", align_corners=False)
            n_t = n_t / n_t.norm(dim=1, keepdim=True).clamp_min(1e-8)
            d_t = F.interpolate(d_t, size=(H, W), mode="bilinear", align_corners=False)
            m_t = F.interpolate(m_t, size=(H, W), mode="nearest")
            c_t = F.interpolate(c_t, size=(H, W), mode="bilinear", align_corners=False)
        return {"normal": n_t, "depth_norm": d_t, "geom_mask": m_t, "curv": c_t}
