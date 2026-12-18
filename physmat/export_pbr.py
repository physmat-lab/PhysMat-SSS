"""5 通道 PBR + 次表面薄度 (u) 工业贴图导出器 + Blender 4.x Principled BSDF 一键材质节点构建脚本生成器。

直接打通 3D 美术、Blender Cycles/EEVEE、Unreal Engine 5 Substrate、Unity HDRP 生产管线！
Dual-Licensed under PhysMat-SSS Strict Dual License (Personal/Academic Free; Enterprise Commercial License Required).
"""
from __future__ import annotations

import json
import pathlib
from typing import Any, Dict

import numpy as np
import torch
from PIL import Image


def _save_tensor_png(t: torch.Tensor, path: pathlib.Path, is_normal: bool = False) -> None:
    arr = t.detach().float().cpu()
    if arr.ndim == 4:
        arr = arr[0]
    if is_normal:
        arr = (arr * 0.5 + 0.5).clamp(0.0, 1.0)
    else:
        arr = arr.clamp(0.0, 1.0)
    if arr.shape[0] == 1:
        img_np = (arr[0].numpy() * 255.0).round().astype(np.uint8)
        Image.fromarray(img_np, mode="L").save(path)
    else:
        img_np = (arr.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
        Image.fromarray(img_np, mode="RGB").save(path)


BLENDER_IMPORT_TEMPLATE = '''"""PhysMat-SSS Auto-Generated Blender 4.x Principled BSDF + Subsurface Scattering Material Importer.

Usage in Blender 4.0+:
  1. Open Scripting workspace -> Open this script -> Click Run Script.
  2. Assign the created material `PhysMat_SSS_Material` to any mesh (works in Cycles & EEVEE Next).
"""
import os
import bpy

TEX_DIR = os.path.dirname(os.path.abspath(__file__))
MAT_NAME = "PhysMat_SSS_Material"

mat = bpy.data.materials.get(MAT_NAME) or bpy.data.materials.new(name=MAT_NAME)
mat.use_nodes = True
nodes = mat.node_tree.nodes
links = mat.node_tree.links
nodes.clear()

out_node = nodes.new("ShaderNodeOutputMaterial")
out_node.location = (600, 0)
bsdf = nodes.new("ShaderNodeBsdfPrincipled")
bsdf.location = (220, 0)
links.new(bsdf.outputs["BSDF"], out_node.inputs["Surface"])

def _load_tex(fname, colorspace="Non-Color", loc=(-420, 0)):
    p = os.path.join(TEX_DIR, fname)
    if not os.path.exists(p):
        return None
    tex = nodes.new("ShaderNodeTexImage")
    tex.image = bpy.data.images.load(p, check_existing=True)
    tex.image.colorspace_settings.name = colorspace
    tex.location = loc
    return tex

t_alb = _load_tex("albedo.png", "sRGB", (-420, 320))
t_ao = _load_tex("ao.png", "Non-Color", (-420, 80))
t_u = _load_tex("subsurface_u.png", "Non-Color", (-420, -160))
t_r = _load_tex("roughness.png", "Non-Color", (-420, -380))
t_n = _load_tex("normal_opengl.png", "Non-Color", (-420, -600))

if t_alb and t_ao:
    mix_ao = nodes.new("ShaderNodeMix")
    mix_ao.data_type = "RGBA"
    mix_ao.blend_type = "MULTIPLY"
    mix_ao.inputs["Factor"].default_value = 0.35
    mix_ao.location = (-80, 260)
    links.new(t_alb.outputs["Color"], mix_ao.inputs[6])
    links.new(t_ao.outputs["Color"], mix_ao.inputs[7])
    links.new(mix_ao.outputs[2], bsdf.inputs["Base Color"])
elif t_alb:
    links.new(t_alb.outputs["Color"], bsdf.inputs["Base Color"])

if t_r:
    links.new(t_r.outputs["Color"], bsdf.inputs["Roughness"])

# Connect our unique Physics-Grounded Subsurface Thickness / Translucency map u(x)!
if t_u:
    if "Subsurface Weight" in bsdf.inputs:
        rgb2bw = nodes.new("ShaderNodeRGBToBW")
        rgb2bw.location = (-80, -120)
        links.new(t_u.outputs["Color"], rgb2bw.inputs["Color"])
        links.new(rgb2bw.outputs["Val"], bsdf.inputs["Subsurface Weight"])
    if "Subsurface Radius" in bsdf.inputs:
        links.new(t_u.outputs["Color"], bsdf.inputs["Subsurface Radius"])
    if "Subsurface Scale" in bsdf.inputs:
        bsdf.inputs["Subsurface Scale"].default_value = 0.025

if t_n:
    nmap = nodes.new("ShaderNodeNormalMap")
    nmap.location = (-80, -560)
    links.new(t_n.outputs["Color"], nmap.inputs["Color"])
    links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])

print("[PhysMat-SSS] Created Blender 4.x PBR+SSS material:", MAT_NAME)
'''


def save_pbr_sss_bundle(fields: Dict[str, Any], out_dir: pathlib.Path | str, write_blender_script: bool = True) -> Dict[str, str]:
    """将 5 通道 PBR+SSS 物理场保存为标准贴图套件 + 元数据 + Blender 4.x 一键导入脚本。"""
    dst = pathlib.Path(out_dir)
    dst.mkdir(parents=True, exist_ok=True)

    paths = {
        "albedo": dst / "albedo.png",
        "normal_opengl": dst / "normal_opengl.png",
        "subsurface_u": dst / "subsurface_u.png",
        "roughness": dst / "roughness.png",
        "ao": dst / "ao.png",
        "mask": dst / "mask.png",
        "metadata": dst / "pbr_metadata.json",
    }
    _save_tensor_png(fields["albedo"], paths["albedo"], is_normal=False)
    _save_tensor_png(fields["normal"], paths["normal_opengl"], is_normal=True)
    _save_tensor_png(fields["subsurface_u"], paths["subsurface_u"], is_normal=False)
    _save_tensor_png(fields["roughness"], paths["roughness"], is_normal=False)
    _save_tensor_png(fields["ao"], paths["ao"], is_normal=False)
    _save_tensor_png(fields["mask"], paths["mask"], is_normal=False)

    meta = {
        "schema": "PHYSMAT_5CH_PBR_SSS_V1",
        "resolution_hw": list(fields["shape_hw"]),
        "translucency_score_u": fields["translucency_score"],
        "material_verdict": "translucent_subsurface" if fields["translucency_score"] >= 0.22 else ("semi_matte" if fields["translucency_score"] >= 0.10 else "opaque_surface"),
        "roughness_scalar": fields["roughness_scalar"],
        "estimated_light_dir_cam": [round(float(v), 4) for v in fields["light_dir"]],
        "latency_ms": fields["latency_ms"],
        "ue5_substrate_guide": "Connect albedo.png -> BaseColor, normal_opengl.png -> Normal (flip G for DirectX), roughness.png -> Roughness, subsurface_u.png -> Subsurface MFP / Opacity.",
        "license_notice": "Dual-licensed: Personal & Academic Non-Commercial Free; Enterprise Commercial License Required (see LICENSE / COMMERCIAL_LICENSE.md).",
    }
    paths["metadata"].write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    if write_blender_script:
        bl_p = dst / "import_to_blender.py"
        bl_p.write_text(BLENDER_IMPORT_TEMPLATE, encoding="utf-8")
        paths["blender_script"] = bl_p

    return {k: str(v) for k, v in paths.items()}
