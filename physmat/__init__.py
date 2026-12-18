"""PhysMat-SSS 极简 3 行公共 Python API（零编译依赖、支持单图与多光融合、原生 4K PBR+SSS 5 通道提取）。

Dual-Licensed under PhysMat-SSS Strict Dual License (Personal/Academic Free; Enterprise Commercial License Required).
"""
from __future__ import annotations

import pathlib
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
from PIL import Image

from physmat.export_pbr import save_pbr_sss_bundle
from physmat.geometry import FallbackNormalFrontend, MoGe2GeometryFrontend
from physmat.guided_4k import Guided4KExtractor
from physmat.model import PhysMat20MV3

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_WEIGHT = REPO_ROOT / "weights" / "physmat_20m_v3_fp16.pt"


def load_extractor(
    weight_path: Optional[str | pathlib.Path] = None,
    device: str = "auto",
    use_moge: bool = True,
    hf_cache_dir: Optional[str | pathlib.Path] = None,
) -> Guided4KExtractor:
    """一键加载 41 MB 纯净 FP16 PhysMat-20M V3 提取器（可选自动挂接 MoGe-2 万物 3D 几何前端）。"""
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    wp = pathlib.Path(weight_path) if weight_path is not None else DEFAULT_WEIGHT
    ckpt = torch.load(wp, map_location=dev, weights_only=True)
    enc = PhysMat20MV3().to(dev).eval()
    enc.load_state_dict({k: v.float() for k, v in ckpt["encoder"].items()})

    geom: Any
    if use_moge:
        try:
            geom = MoGe2GeometryFrontend("microsoft/moge-2-vitb-normal", device=dev, cache_dir=hf_cache_dir)
        except Exception:
            geom = FallbackNormalFrontend(device=dev)
    else:
        geom = FallbackNormalFrontend(device=dev)
    return Guided4KExtractor(enc, geom, base_res=256)


def extract_pbr_sss(
    images: Sequence[str | pathlib.Path | Image.Image],
    out_dir: Optional[str | pathlib.Path] = None,
    device: str = "auto",
    use_moge: bool = True,
    hf_cache_dir: Optional[str | pathlib.Path] = None,
    write_blender_script: bool = True,
) -> Dict[str, Any]:
    """输入 1 张（或 2–4 张不同光照）任意分辨率照片，毫秒级输出 5 通道 PBR+SSS 物理贴图。"""
    extractor = load_extractor(device=device, use_moge=use_moge, hf_cache_dir=hf_cache_dir)
    tensors: List[torch.Tensor] = []
    for item in images:
        im = item.convert("RGB") if isinstance(item, Image.Image) else Image.open(item).convert("RGB")
        arr = np.asarray(im, dtype=np.float32) / 255.0
        tensors.append(torch.from_numpy(np.transpose(arr, (2, 0, 1))).unsqueeze(0))
    fields = extractor.extract(tensors)
    if out_dir is not None:
        fields["saved_files"] = save_pbr_sss_bundle(fields, out_dir, write_blender_script=write_blender_script)
    return fields


__all__ = ["PhysMat20MV3", "Guided4KExtractor", "load_extractor", "extract_pbr_sss", "save_pbr_sss_bundle"]
