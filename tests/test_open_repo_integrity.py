"""PhysMat-SSS Red-Team OPSEC, Zero-Leakage, Metadata & Functional Verification Suite (Fail-Closed)."""
from __future__ import annotations

import ast
import json
import pathlib
import subprocess
import sys
import tempfile

import numpy as np
import torch
from PIL import Image

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
PARENT_ROOT = REPO_ROOT.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Red-team forbidden tokens: proprietary internals + personal/device/host identity fingerprints
FORBIDDEN_TEXT_TOKENS = [
    "private_core",
    "analytic_4d_sss",
    "triton_4d_sss",
    "cinema_sss_renderer",
    "0 KB LUT",
    "0KB LUT",
    "Triton",
    "triton",
    "flint.arb",
    "C_CH_3X4",
    "C_THIN_9",
    "C_TERM_6",
    "C_BACK_B1_12",
    "C_FRONT_F1_20",
    "0.9231884544",
    "-0.38910",
    "20.13229",
    "-21.67130",
    "34.19154",
    "-29.54605",
    "1.46321",
    "-8.31378",
    "25.00000",
    # Personal / host / device privacy fingerprints (allow explicit public business inbox fanmo2004@outlook.com)
    "GT77HX",
    "LocalSpace",
    "C:\\Users",
    "mofan20040518",
    "0518",
    "gmail.com",
    "4090",
    "Digital Emily",
    "LeePerrySmith",
    "SIGReg",
    "SADL",
]

FORBIDDEN_BINARY_BYTES = [
    b"GT77HX",
    b"LocalSpace",
    b"Users\\",
    b"mofan",
    b"Mofan",
    b"0518",
    b"gmail.com",
    b"private_core",
    b"triton",
    b"analytic_4d",
]


def test_redteam_opsec_and_zero_leak() -> dict:
    violations = []
    scanned_text = 0
    scanned_pngs = 0

    for f in REPO_ROOT.rglob("*"):
        if not f.is_file() or "__pycache__" in f.parts or ".git" in f.parts or "outputs" in f.parts:
            continue
        if f.name == "test_open_repo_integrity.py":
            continue

        if f.suffix.lower() in (".py", ".md", ".txt", ".toml", ".json") or f.name in ("LICENSE", "NOTICE"):
            scanned_text += 1
            txt = f.read_text(encoding="utf-8", errors="ignore")
            for tok in FORBIDDEN_TEXT_TOKENS:
                if tok in txt:
                    violations.append(f"TEXT {f.relative_to(REPO_ROOT)} contains forbidden token: {tok}")
            if f.suffix.lower() == ".py":
                tree = ast.parse(txt)
                for node in ast.walk(tree):
                    if isinstance(node, ast.ImportFrom) and node.module and "private" in node.module:
                        violations.append(f"AST {f.relative_to(REPO_ROOT)} imports {node.module}")
                    if isinstance(node, ast.Import):
                        for alias in node.names:
                            if "private" in alias.name:
                                violations.append(f"AST {f.relative_to(REPO_ROOT)} imports {alias.name}")

        elif f.suffix.lower() == ".png":
            scanned_pngs += 1
            with Image.open(f) as im:
                # Reject any embedded software/author/comment text metadata chunks in public PNGs
                for k, v in im.info.items():
                    if k.lower() in ("software", "author", "comment", "description", "source", "exif"):
                        violations.append(f"PNG_META {f.relative_to(REPO_ROOT)} has metadata key {k}={str(v)[:40]}")

    w_path = REPO_ROOT / "weights" / "physmat_20m_v3_fp16.pt"
    assert w_path.exists(), f"Missing release weight: {w_path}"
    raw_bytes = w_path.read_bytes()
    for btok in FORBIDDEN_BINARY_BYTES:
        if btok in raw_bytes:
            violations.append(f"WEIGHT_BIN contains forbidden bytes: {btok!r}")

    ckpt = torch.load(w_path, map_location="cpu", weights_only=True)
    for sec, sd in ckpt.items():
        for k in sd.keys():
            for tok in FORBIDDEN_TEXT_TOKENS:
                if tok in k:
                    violations.append(f"WEIGHT_KEY {sec}.{k} contains {tok}")

    assert not violations, f"RED-TEAM OPSEC AUDIT FAILED ({len(violations)} issues): {violations}"
    return {
        "scanned_text_files": scanned_text,
        "scanned_pngs": scanned_pngs,
        "weight_mb": round(len(raw_bytes) / 1e6, 2),
        "violations": 0,
    }


def test_dual_license_compliance() -> dict:
    lic = (REPO_ROOT / "LICENSE").read_text(encoding="utf-8")
    com = (REPO_ROOT / "COMMERCIAL_LICENSE.md").read_text(encoding="utf-8")
    for kw in ["Commercial Entity", "Model Distillation", "企业商业许可协议", "PhysMat-SSS Authors"]:
        assert kw in lic, f"LICENSE missing required clause: {kw}"
    for kw in ["Tier 1", "Tier 2", "Tier 3", "Commercial License Agreement"]:
        assert kw in com, f"COMMERCIAL_LICENSE.md missing section: {kw}"
    return {"dual_license_verified": True}


def test_cli_and_blender_export_contract() -> dict:
    real_candidates = [
        PARENT_ROOT / "benchmarks" / "stanford_orb" / "blender_LDR" / "cup_scene007" / "train" / "0000.png",
        PARENT_ROOT / "benchmarks" / "mitsuba3_512spp_authority" / "jade_ring_jade_true_back.png",
    ]
    real_img = next((p for p in real_candidates if p.exists()), None)

    with tempfile.TemporaryDirectory() as td:
        td_p = pathlib.Path(td)
        if real_img is not None:
            Image.open(real_img).convert("RGB").resize((512, 512), Image.BICUBIC).save(td_p / "benchmark_input.png")
            img_p = td_p / "benchmark_input.png"
            source_tag = real_img.name
        else:
            img_p = td_p / "contract_input.png"
            Image.fromarray(np.full((256, 256, 3), 128, dtype=np.uint8)).save(img_p)
            source_tag = "neutral_gray_contract"

        out_dir = td_p / "out_pbr"
        proc = subprocess.run(
            [sys.executable, "-m", "physmat.cli", str(img_p), "-o", str(out_dir), "--device", "cpu", "--no-moge"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        summary = json.loads(proc.stdout)
        expected = [
            "albedo.png", "normal_opengl.png", "subsurface_u.png", "roughness.png",
            "ao.png", "mask.png", "pbr_metadata.json", "import_to_blender.py",
        ]
        for fn in expected:
            assert (out_dir / fn).exists(), f"Missing exported file: {fn}"
        ast.parse((out_dir / "import_to_blender.py").read_text(encoding="utf-8"))
        return {"input_source": source_tag, "cli_cpu_ms": summary["latency_ms"], "exported_files": len(expected)}


def test_comfyui_node_contract() -> dict:
    from comfyui_nodes import NODE_CLASS_MAPPINGS
    node = NODE_CLASS_MAPPINGS["PhysMat5ChExtractorNode"]()
    tensor_in = torch.full((2, 256, 256, 3), 0.5, dtype=torch.float32)
    alb, nrm, u, rgh, ao, mk, score = node.extract_maps(tensor_in, device="cpu", use_moge_geometry=False, multi_light_fusion=True)
    assert alb.shape == (1, 256, 256, 3) and torch.isfinite(alb).all()
    assert nrm.shape == (1, 256, 256, 3) and torch.isfinite(nrm).all()
    assert u.shape == (1, 256, 256, 3) and torch.isfinite(u).all()
    assert mk.shape == (1, 256, 256)
    assert 0.0 <= score <= 1.0
    return {"comfyui_contract_ok": True}


def main() -> None:
    report = {
        "redteam_opsec_audit": test_redteam_opsec_and_zero_leak(),
        "dual_license_check": test_dual_license_compliance(),
        "cli_and_blender_contract": test_cli_and_blender_export_contract(),
        "comfyui_node_contract": test_comfyui_node_contract(),
        "all_passed": True,
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
