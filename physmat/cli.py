"""PhysMat-SSS 一键命令行工具：30 秒从任意照片导出 5 通道 PBR+SSS 贴图与 Blender 4.x 自动导入脚本。

示例：
  physmat-extract photo.jpg -o ./out_pbr --blender
  physmat-extract light1.jpg light2.jpg -o ./out_dual --device cpu --no-moge
"""
from __future__ import annotations

import argparse
import json
import pathlib

from physmat import extract_pbr_sss


def main() -> None:
    ap = argparse.ArgumentParser(description="PhysMat-SSS: 5-Channel PBR + Subsurface Thickness (u) Extractor")
    ap.add_argument("images", nargs="+", help="输入 1 张或多张不同光照图像路径")
    ap.add_argument("-o", "--out", required=True, help="输出贴图套件目录")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"], help="运行设备")
    ap.add_argument("--no-moge", action="store_true", help="跳过 MoGe-2 下载，使用零依赖轻量几何回退前端")
    ap.add_argument("--hf-cache", default="", help="可选 HuggingFace 本地缓存目录")
    ap.add_argument("--no-blender", action="store_true", help="不生成 import_to_blender.py")
    args = ap.parse_args()

    res = extract_pbr_sss(
        images=args.images,
        out_dir=pathlib.Path(args.out),
        device=args.device,
        use_moge=not args.no_moge,
        hf_cache_dir=args.hf_cache or None,
        write_blender_script=not args.no_blender,
    )
    summary = {
        "resolution_hw": res["shape_hw"],
        "latency_ms": res["latency_ms"],
        "translucency_score_u": res["translucency_score"],
        "roughness_scalar": res["roughness_scalar"],
        "saved_files": res["saved_files"],
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
