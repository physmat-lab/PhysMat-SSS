"""PhysMat-SSS ComfyUI 零编译自定义节点：单图或多光输入一键输出 5 通道 PBR+SSS 贴图（Albedo / Normal / Subsurface u / Roughness / AO / Mask）。

安装方式：直接将本仓库放进 `ComfyUI/custom_nodes/PhysMat-SSS`，无需编译 nvdiffrast 或 Apex！
Dual-Licensed under PhysMat-SSS Strict Dual License (Personal/Academic Free; Enterprise Commercial License Required).
"""
from __future__ import annotations

import pathlib
import sys
from typing import Any, Dict, Tuple

import torch

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from physmat import load_extractor


class PhysMat5ChExtractorNode:
    """ComfyUI Node: 输入任意分辨率 IMAGE [B, H, W, 3]，极速拆解 5 通道物理材质场（含次表面薄度 u）。"""

    _CACHE: Dict[Tuple[str, bool], Any] = {}

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "image": ("IMAGE",),
                "device": (["auto", "cuda", "cpu"], {"default": "auto"}),
                "use_moge_geometry": ("BOOLEAN", {"default": True}),
                "multi_light_fusion": ("BOOLEAN", {"default": False}),
            }
        }

    RETURN_TYPES = ("IMAGE", "IMAGE", "IMAGE", "IMAGE", "IMAGE", "MASK", "FLOAT")
    RETURN_NAMES = ("albedo", "normal_opengl", "subsurface_u", "roughness", "ao", "mask", "translucency_score")
    FUNCTION = "extract_maps"
    CATEGORY = "PhysMat-SSS / Inverse Rendering"

    def _get_extractor(self, device: str, use_moge: bool):
        key = (device, use_moge)
        if key not in self._CACHE:
            self._CACHE[key] = load_extractor(device=device, use_moge=use_moge)
        return self._CACHE[key]

    @torch.no_grad()
    def extract_maps(self, image: torch.Tensor, device: str = "auto", use_moge_geometry: bool = True, multi_light_fusion: bool = False):
        """ComfyUI IMAGE tensor format: [B, H, W, 3] float32 in [0, 1]."""
        ext = self._get_extractor(device, use_moge_geometry)
        B = image.shape[0]
        if multi_light_fusion and B > 1:
            frames = [image[i : i + 1].permute(0, 3, 1, 2).contiguous() for i in range(B)]
            out = ext.extract(frames)
            outs = [out]
        else:
            outs = [ext.extract([image[i : i + 1].permute(0, 3, 1, 2).contiguous()]) for i in range(B)]

        def _pack_rgb(key: str, is_norm: bool = False) -> torch.Tensor:
            xs = []
            for o in outs:
                t = o[key].detach().float().cpu()
                if is_norm:
                    t = (t * 0.5 + 0.5).clamp(0.0, 1.0)
                else:
                    t = t.clamp(0.0, 1.0)
                if t.shape[1] == 1:
                    t = t.expand(-1, 3, -1, -1)
                xs.append(t.permute(0, 2, 3, 1))
            return torch.cat(xs, dim=0)

        masks = torch.cat([o["mask"].detach().float().cpu()[:, 0] for o in outs], dim=0)
        mean_u = float(sum(o["translucency_score"] for o in outs) / max(len(outs), 1))
        return (
            _pack_rgb("albedo"),
            _pack_rgb("normal", is_norm=True),
            _pack_rgb("subsurface_u"),
            _pack_rgb("roughness"),
            _pack_rgb("ao"),
            masks,
            round(mean_u, 4),
        )


NODE_CLASS_MAPPINGS = {"PhysMat5ChExtractorNode": PhysMat5ChExtractorNode}
NODE_DISPLAY_NAME_MAPPINGS = {"PhysMat5ChExtractorNode": "PhysMat-SSS 5-Channel PBR+SSS Extractor"}
