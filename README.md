> **[简体中文企业接入指南与免费试跑 (README_CN.md)](./README_CN.md)** · **[中国企业断网专线 & 人民币通道](https://physmatlab.com/cn-enterprise.html)**

---
license: other
license_name: physmat-dual-license-v1
license_link: LICENSE
library_name: pytorch
pipeline_tag: image-to-image
tags:
  - inverse-rendering
  - pbr
  - subsurface-scattering
  - material-estimation
  - normal-estimation
  - albedo
  - roughness
  - 3d-assets
  - blender
  - comfyui
  - pytorch
  - physmat-sss
datasets:
  - fanmo2004222/physmat-4dsss-4modality-physics-v1
---

# PhysMat-SSS

**Lightweight 5-Channel PBR + Subsurface Scattering Thickness (`u`) Material Estimator (`20.46M` · `40.98 MB` FP16 · `4K` Guided Lifting in `75.4 ms` / `< 2.8 GB` VRAM)**

[Official Website (`physmatlab.com`)](https://physmatlab.com?utm_source=huggingface&utm_medium=model_card&utm_campaign=PhysMat-SSS) · [HuggingFace Model Hub](https://huggingface.co/fanmo2004222/PhysMat-SSS) · [GitHub & ComfyUI Node](https://github.com/physmat-lab/PhysMat-SSS) · [50K 4-Modality Dataset (GitHub)](https://github.com/physmat-lab/physmat-4modality-50k-dataset) · [4-Modality Physics Dataset (HF)](https://huggingface.co/datasets/fanmo2004222/physmat-4dsss-4modality-physics-v1)

`PhysMat-SSS` is a compact (`20.46M` parameters, `40.98 MB` FP16) feed-forward inverse rendering model that decomposes single or multi-light RGB photographs into spatially varying PBR maps—including an explicit **subsurface optical thinness / translucency map `u(x) ∈ [0, 1]`** alongside Albedo, Surface Normals, Roughness, and Ambient Occlusion.

If you are an individual creator, researcher, or technical artist, **you are welcome to download the weights and test them directly on your own photographs** via CLI, Python, Blender 4.x, or ComfyUI.

> **Dual License Notice**: Free for **non-commercial personal use and non-profit academic research**. **All commercial and enterprise use (including paid client work, SaaS/API hosting, and model distillation) is strictly prohibited without a written Commercial License.** See [LICENSE](./LICENSE) and [COMMERCIAL_LICENSE.md](./COMMERCIAL_LICENSE.md).

---

## 1. Key Capabilities

- **Explicit Subsurface Channel (`u`)**: Standard intrinsic decomposition models typically output surface-only BRDF buffers (`Albedo`, `Normal`, `Roughness`). `PhysMat-SSS` additionally predicts a bounded 3-channel subsurface translucency field `u(x)` suitable for Blender 4.x `Principled BSDF` (`Subsurface Weight` / `Subsurface Radius`), Unreal Engine 5 `Substrate`, and translucent vs. opaque material analysis.
- **Decoupled Geometry & Physics**: Uses a frozen open-world geometric prior ([Microsoft MoGe-2](https://github.com/microsoft/MoGe), MIT License, optional at runtime) so the `20.46M` network focuses on physical light-transport disentanglement (`Albedo`, `u`, bounded normal refinement, `AO`, and `Roughness`).
- **Resolution-Independent up to 4K**: Runs neural inference at `256×256` and lifts high-frequency surface detail to `1080p` / `4K UHD` via closed-form O(N) guided filtering (`< 2.8 GB` peak VRAM).
- **Zero Custom Compilation**: Pure PyTorch implementation with minimal dependencies (`torch`, `numpy`, `pillow`). No `nvdiffrast`, `apex`, or custom CUDA extensions required; runs on consumer GPUs as well as standalone CPU (`~150 ms`).
- **Single-Image & Multi-Light Fusion**: Works from a single photograph and supports passing 2–4 images captured under different lighting directions for improved material separation.

---

## 2. Architecture & Training Overview (Black-Box Summary)

| Item | Specification |
| :--- | :--- |
| **Model** | `PhysMat20MV3` (Geometry-guided ConvNeXt + multi-scale FPN with multi-view confidence fusion) |
| **Size** | `20.46M` parameters (`40.98 MB` FP16 checkpoint: `weights/physmat_20m_v3_fp16.pt`) |
| **Training Supervision** | Trained end-to-end with a proprietary, energy-conserving physically based subsurface light-transport simulation pipeline covering opaque dielectrics and translucent media across varied geometry and lighting |
| **Exported Outputs** | `albedo.png`, `normal_opengl.png`, `subsurface_u.png`, `roughness.png`, `ao.png`, `mask.png`, `pbr_metadata.json`, `import_to_blender.py` |

*(Note: The proprietary simulation supervision pipeline and closed-source real-time subsurface rendering SDK are not part of this repository; this release provides the standalone neural estimator and standard open-source export tools.)*

---

## 3. Quantitative Evaluation Summary

All `PhysMat-SSS` metrics below were measured zero-shot (0-minute feed-forward, end-to-end with `MoGe-2`) on a single **16 GB consumer GPU**. External reference figures are cited from their respective publications for system-scale context.

### 3.1 Footprint Context (Published Literature Reference)

| Method | Parameters | Typical VRAM | Custom CUDA Build | Subsurface `u` Output | Primary Paradigm |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **UniRelight** (NeurIPS 2025) | `~7B` | `24–48 GB` | Yes | No | Video diffusion relighting (`480×848`) |
| **DiffusionRenderer** (CVPR 2025) | `~1.1B+` | `24 GB+` | Yes | No | Generative video inverse/forward rendering |
| **Marigold / RGB-X / IC-Light** | `850M–2.5B` | `12–16 GB` | Varies | No | Diffusion-based intrinsic estimation / relighting |
| **RelitLRM** (ICLR 2025) | `~400M` | A100-class | Yes | No | Sparse multi-view (4–8 views) feed-forward 3DGS |
| **PhysMat-SSS (v0.3.1 Tiny)** | **`20.46M`** (`+86M` MoGe-2) | **`1.3–2.7 GB`** | **No (Pure PyTorch)** | **Yes (3-ch `u`)** | **Zero-shot 1–4 view PBR+SSS extraction up to 4K** |

### 3.2 Benchmark Highlights (`v0.3.1 Tiny`, End-to-End with `MoGe-2`)

- **Independent Unbiased Path-Tracing (`Mitsuba 3.9.1 volpath`, 2 unseen meshes × 4 materials × front/back lights)**:
  - Translucent vs. opaque discrimination: **Dual-light `ROC-AUC = 1.0000`**, Single-image all-16 `ROC-AUC = 0.9062`, Single-image backlight `ROC-AUC = 0.8750`.
  - Front-to-back cross-engine relighting (translucent subset): `+1.03 dB` PSNR-L over surface-only `BRDF (u=0)` ablation and `-32.6%` perceptual `LPIPS` error (`0.1831` vs `0.2715`).
- **Real-World Natural Illumination (`Stanford-ORB` Subset, 0-min Feed-Forward)**:
  - `car_scene004` cross-HDRI (`.exr`) relighting: `PSNR-H = 25.91 dB`, `PSNR-L = 21.81 dB`, `SSIM = 0.6617`, `LPIPS = 0.1364`. *(Published full-dataset references for per-object optimization: `Neural-PBIR` `28.82 / 36.80`, `IllumiNeRF` `25.56 / 32.74`; 6-view `RelitLRM` `24.67 / 31.52`.)*
  - `cup_scene007` outdoor real photographs (8 views): opaque ceramic estimated at mean `u = 0.0440` (cross-view albedo std `0.0272`).
- **Temporal Stability & Subsurface Anomaly Localization**:
  - 16-frame rotating-light sequence: frame-to-frame albedo L1 drift `0.0353`.
  - Color-matched hidden subsurface defect test (unseen geometry): front-RGB baseline `AUC = 0.3281` vs. `PhysMat-SSS` single-backlight `AUC = 0.9586` (dual-light best case `0.9992`).
- **Runtime & Peak VRAM (`MoGe-2 + PhysMat20MV3 + Guided4K`, 16 GB Consumer GPU)**:
  - `512×512`: `65.1 ms` (`1.31 GB`) | `1920×1080`: `69.4 ms` (`1.42 GB`) | `3840×2160 (4K)`: `75.4 ms` (`2.74 GB`).
  - Standalone CPU (`256×256`, fallback geometry): `~150 ms`.

![PhysMat-SSS Quantitative Evaluation Overview](./assets/evaluation_summary.png)

---

## 4. Quick Start (Try It on Your Own Photos)

### Install (Zero Compilation)

```bash
pip install -r requirements.txt
pip install -e .

# Recommended optional open-world 3D geometry prior (MIT License):
pip install --no-deps git+https://github.com/microsoft/MoGe.git
```

### Download Checkpoint from HuggingFace Hub

```bash
# CLI download (40.98 MB FP16 checkpoint)
hf download fanmo2004222/PhysMat-SSS weights/physmat_20m_v3_fp16.pt --local-dir .
```

```python
from huggingface_hub import hf_hub_download
from physmat import load_extractor

ckpt_path = hf_hub_download(repo_id="fanmo2004222/PhysMat-SSS", filename="weights/physmat_20m_v3_fp16.pt")
extractor = load_extractor(weight_path=ckpt_path, device="auto", use_moge=False)
```

### CLI (Exports 5-Channel PBR+SSS Maps + Blender 4.x Script)

```bash
# Single photograph
physmat-extract path/to/your_photo.jpg -o ./output_pbr

# Multi-light fusion (2-4 photos under different lighting angles)
physmat-extract path/to/light_1.jpg path/to/light_2.jpg -o ./output_dual

# CPU-only offline mode (no extra model download)
physmat-extract path/to/your_photo.jpg -o ./output_cpu --device cpu --no-moge
```

Open `./output_pbr/import_to_blender.py` in **Blender 4.0+** (`Scripting` tab -> `Run Script`) to build a wired `Principled BSDF` material node tree automatically.

### Python API

```python
from physmat import extract_pbr_sss

maps = extract_pbr_sss(["path/to/your_photo.jpg"], out_dir="./output_pbr")
print("Mean subsurface thinness u:", maps["translucency_score"])
```

### ComfyUI Custom Node

Copy this repository into `ComfyUI/custom_nodes/PhysMat-SSS` and restart ComfyUI. Search for **`PhysMat-SSS 5-Channel PBR+SSS Extractor`**.

### Local Web Utility

```bash
python demo_open_app.py --port 8780
# Or preload a real local image:
python demo_open_app.py --port 8780 --sample path/to/your_photo.jpg
```

---

## 5. Known Limitations & Planned Expansion

- **Current Scope (`v0.3.1 Tiny 20M`)**: Intended for foreground objects, portraits, translucent materials, and inspection subjects. Complex full-room multi-object scenes with mirror inter-reflections exceed a `20M` backbone's capacity.
- **Metallic Surfaces**: Explicit `Metallic` estimation is not included in `v0.3.1`; current weights assume dielectric or translucent surfaces.
- **Upstream Geometry Dependence**: Under severe backlighting on fine spiky structures, zero-shot monocular normal estimation errors remain the dominant factor affecting downstream relighting accuracy.
- **Community-Driven Roadmap**: Based on feedback from this initial `20M Tiny` release, larger capacity checkpoints (`Base ~90M` with explicit `Metallic` support and broader asset coverage, followed by `Pro ~300M`) are planned.

---

## 6. Feedback & Licensing

- **Personal / Academic Users**: Please feel free to test on real photos and open an issue with sample failure cases or feature requests.
- **Commercial Entities**: Commercial use requires a written license; see [LICENSE](./LICENSE) and [COMMERCIAL_LICENSE.md](./COMMERCIAL_LICENSE.md).

---

## 7. Companion Datasets, Hosted MCP, Base Mainnet x402 & Pro / Enterprise Suite

- **Companion Physical AI Datasets**:
  - [`physmat-4modality-50k-dataset` (GitHub)](https://github.com/physmat-lab/physmat-4modality-50k-dataset) — Conservation-verified 4-modality sensor dataset (RGB, 8–14 μm radiometric LWIR, spectral, polarization) & 50K subsurface grid.
  - [`fanmo2004222/physmat-4dsss-4modality-physics-v1` (HuggingFace)](https://huggingface.co/datasets/fanmo2004222/physmat-4dsss-4modality-physics-v1) — Open preview Parquet & physics conservation benchmarks.
- **Connect Instant Remote MCP (Zero Login Free Tier)**: `https://api.physmatlab.com/mcp` — [Live Browser Sandbox & `.mcp.json` Setup](https://physmatlab.com/mcp.html?utm_source=huggingface&utm_medium=model_card&utm_campaign=PhysMat-SSS)
- **Official Base Mainnet x402 Signal & Tool Manifest**: [`https://api.physmatlab.com/.well-known/x402.json`](https://api.physmatlab.com/.well-known/x402.json) (PayAI gasless EIP-3009 USDC, `$0.05–$0.25/call` + 5 free live samples at [`/qed/v1/sample/tomo`](https://api.physmatlab.com/qed/v1/sample/tomo))
- **Pro & Commercial Licensing**: [4K 20-Export Pack ($19) · 5-Engine Studio Pack ($199–$799) · RatchetGuard Pro ($39/mo) · 5-Day GPU Roofline Audit ($3,500)](https://physmatlab.com/pricing.html?utm_source=huggingface&utm_medium=model_card&utm_campaign=PhysMat-SSS) · [Enterprise NDA & Custom Pipelines](https://physmatlab.com/enterprise.html?utm_source=huggingface&utm_medium=model_card&utm_campaign=PhysMat-SSS)
