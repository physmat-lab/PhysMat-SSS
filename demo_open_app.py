"""PhysMat-SSS Local Open-Source Evaluation & Export Utility (127.0.0.1 loopback only).

Strictly open-source preview (standard Lambert + Blinn-Phong + wrap approximation; no proprietary kernels).
No synthetic placeholder images are generated: loads user-uploaded local photos or an explicitly provided
real image via `--sample <path>`.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import pathlib
import sys
import tempfile
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from PIL import Image

REPO_ROOT = pathlib.Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from physmat import load_extractor, save_pbr_sss_bundle


def _b64_jpg(t_chw: torch.Tensor, q: int = 92) -> str:
    arr = (t_chw.detach().float().clamp(0.0, 1.0).cpu().permute(1, 2, 0).numpy() * 255.0).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=q)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _open_pbr_preview(fields: Dict[str, Any], lx: float, ly: float, lz: float, intensity: float = 2.4) -> torch.Tensor:
    """Standard public Lambert + Blinn-Phong + wrap approximation preview (zero proprietary kernels)."""
    n = fields["normal"]
    a = fields["albedo"]
    u = fields["subsurface_u"]
    ao = fields["ao"]
    mk = fields["mask"]
    if mk.mean().item() < 0.04:
        mk = torch.ones_like(mk)
    dev = n.device
    lv = torch.tensor([lx, ly, lz], device=dev, dtype=torch.float32)
    lv = (lv / lv.norm().clamp_min(1e-6)).view(1, 3, 1, 1)
    vv = torch.tensor([0.0, 0.0, 1.0], device=dev).view(1, 3, 1, 1)
    hv = lv + vv
    hv = hv / hv.norm(dim=1, keepdim=True).clamp_min(1e-6)

    ndl = (n * lv).sum(dim=1, keepdim=True)
    ndh = (n * hv).sum(dim=1, keepdim=True).clamp_min(0.0)
    wrap_diff = ((ndl + 0.30 * u) / (1.0 + 0.30 * u)).clamp_min(0.0)
    back_approx = (-ndl).clamp_min(0.0) * (u * u) * 0.45
    spec = torch.pow(ndh, 36.0) * 0.14 * (ndl > 0).float()
    hdr = (a * (wrap_diff + back_approx) * (intensity * 0.35) + spec * (intensity * 0.35) + 0.12 * ao * a) * mk + 0.04 * (1.0 - mk)
    mapped = ((hdr * (2.51 * hdr + 0.03)) / (hdr * (2.43 * hdr + 0.59) + 0.14)).clamp(0.0, 1.0)
    return torch.pow(mapped.clamp_min(1e-7), 1.0 / 2.2)


HTML_OPEN = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>PhysMat-SSS 本地评估与材质导出工具 (v0.3.1)</title>
<style>
  :root { --bg:#0f1115; --panel:#161920; --border:#272c36; --accent:#3b82f6; --text:#e6e8ec; --muted:#8f96a3; }
  * { box-sizing:border-box; margin:0; padding:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","Microsoft YaHei",sans-serif; }
  body { background:var(--bg); color:var(--text); padding:20px 26px; font-size:13px; }
  header { display:flex; justify-content:space-between; align-items:baseline; border-bottom:1px solid var(--border); padding-bottom:12px; margin-bottom:18px; flex-wrap:wrap; gap:10px; }
  h1 { font-size:17px; font-weight:600; letter-spacing:0.1px; }
  .meta { font-size:12px; color:var(--muted); }
  .grid { display:grid; grid-template-columns:340px 1fr; gap:18px; align-items:start; }
  @media (max-width:980px){ .grid { grid-template-columns:1fr; } }
  .card { background:var(--panel); border:1px solid var(--border); border-radius:8px; padding:16px; }
  .card h2 { font-size:13px; font-weight:600; color:#cfd5df; margin-bottom:12px; }
  .uploadBox { border:1px dashed #3b4252; border-radius:6px; padding:14px; background:#12151b; text-align:center; }
  .uploadBox p { color:var(--muted); font-size:12px; margin-bottom:10px; line-height:1.5; }
  a.btn { display:inline-block; background:#1f2937; color:#e6e8ec; border:1px solid #3b4252; border-radius:6px; padding:7px 12px; text-decoration:none; font-size:12px; margin-top:10px; }
  a.btn.ready { background:#1d4ed8; border-color:#2563eb; color:#fff; }
  a.btn.disabled { opacity:0.45; pointer-events:none; }
  .kpi { display:grid; grid-template-columns:1fr 1fr; gap:8px; margin-top:14px; }
  .kpiBox { background:#11141a; border:1px solid var(--border); border-radius:6px; padding:10px; }
  .kpiBox .v { font-size:15px; font-weight:600; color:#f3f4f6; }
  .kpiBox .k { font-size:11px; color:var(--muted); margin-top:3px; }
  .maps { display:grid; grid-template-columns:repeat(3, 1fr); gap:10px; }
  .mapBox { background:#11141a; border:1px solid var(--border); border-radius:6px; padding:8px; text-align:center; }
  .mapBox img { width:100%; aspect-ratio:1/1; object-fit:contain; border-radius:4px; background:#090b0f; display:block; }
  .mapBox span { display:block; font-size:11.5px; color:var(--muted); margin-top:6px; }
  .emptyState { padding:56px 20px; text-align:center; color:var(--muted); border:1px dashed var(--border); border-radius:6px; background:#11141a; line-height:1.7; }
  .footerNote { font-size:11.5px; color:var(--muted); line-height:1.6; margin-top:14px; padding-top:10px; border-top:1px solid var(--border); }
</style>
</head>
<body>
<header>
  <div><h1>PhysMat-SSS 本地评估与 5 通道材质导出工具 <span class="meta">v0.3.1 · 20.46M</span></h1></div>
  <div class="meta">双轨许可：个人及非营利学术免费 · 企业商业使用须书面授权 (详见 COMMERCIAL_LICENSE.md)</div>
</header>
<div class="grid">
  <div class="card">
    <h2>输入图像与导出</h2>
    <div class="uploadBox">
      <p>请选择 1 张本地真实照片（或按住 Ctrl 多选 2–4 张不同光照照片进行多光融合）。本工具不内置合成占位图。</p>
      <input type="file" id="fi" accept="image/*" multiple style="width:100%;font-size:12px;color:#cbd5e1;" onchange="up()">
    </div>
    <div>
      <a class="btn disabled" id="dlBtn" href="/api/download_zip" download="physmat_5ch_pbr_sss.zip">导出 5 通道 PBR+SSS 与 Blender 4.x 脚本 (.zip)</a>
    </div>
    <div class="kpi">
      <div class="kpiBox"><div class="v" id="kMs">--</div><div class="k">解耦耗时 (ms)</div></div>
      <div class="kpiBox"><div class="v" id="kU">--</div><div class="k">前景薄度均值 u</div></div>
      <div class="kpiBox"><div class="v" id="kRes">--</div><div class="k">输出分辨率</div></div>
      <div class="kpiBox"><div class="v" id="kRough">--</div><div class="k">估算粗糙度</div></div>
    </div>
    <div class="footerNote">
      <b>许可与范围说明：</b><br>
      · 开源推理包仅包含公开标准预览（Lambert + Blinn-Phong + 简化 Wrap）；<br>
      · 企业商业许可与独立闭源解析渲染引擎评估请查阅仓库内 <code>LICENSE</code> 与 <code>COMMERCIAL_LICENSE.md</code>。
    </div>
  </div>
  <div class="card">
    <h2>分解输出（5 通道 PBR + 次表面薄度 u）</h2>
    <div id="emptyHint" class="emptyState">
      等待输入图像。<br>
      请在左侧选择本地图像文件，或在启动命令中通过 <code>--sample &lt;图像路径&gt;</code> 指定真实评测图片。
    </div>
    <div class="maps" id="mapsGrid" style="display:none;">
      <div class="mapBox"><img id="mOrig"><span>输入原图</span></div>
      <div class="mapBox"><img id="mPrev"><span>标准公开 PBR 预览</span></div>
      <div class="mapBox"><img id="mAlb"><span>表皮反照率 (Albedo)</span></div>
      <div class="mapBox"><img id="mU"><span>次表面薄度 (Subsurface u)</span></div>
      <div class="mapBox"><img id="mNorm"><span>表面法线 (OpenGL Normal)</span></div>
      <div class="mapBox"><img id="mAo"><span>环境遮蔽 (AO)</span></div>
    </div>
  </div>
</div>
<script>
function show(d){
  if(!d || !d.has_sample) return;
  document.getElementById('emptyHint').style.display = 'none';
  document.getElementById('mapsGrid').style.display = 'grid';
  const btn = document.getElementById('dlBtn');
  btn.className = 'btn ready';
  document.getElementById('kMs').textContent = d.latency_ms + ' ms';
  document.getElementById('kU').textContent = d.translucency_score;
  document.getElementById('kRes').textContent = d.res_hw[1] + ' × ' + d.res_hw[0];
  document.getElementById('kRough').textContent = d.roughness_scalar;
  document.getElementById('mOrig').src = d.orig;
  document.getElementById('mPrev').src = d.preview;
  document.getElementById('mAlb').src = d.albedo;
  document.getElementById('mU').src = d.subsurface_u;
  document.getElementById('mNorm').src = d.normal;
  document.getElementById('mAo').src = d.ao;
}
async function up(){
  const fs = document.getElementById('fi').files;
  if(!fs.length) return;
  const b64s = [];
  for(let i=0;i<Math.min(fs.length,4);i++){
    b64s.push(await new Promise(res=>{ const fr=new FileReader(); fr.onload=()=>res(fr.result); fr.readAsDataURL(fs[i]); }));
  }
  const r = await fetch('/api/extract', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({images:b64s})});
  show(await r.json());
}
fetch('/api/init').then(r=>r.json()).then(show);
</script>
</body>
</html>"""


def run_open_demo(port: int = 8780, sample_path: Optional[str] = None, use_moge: bool = True) -> None:
    ext = load_extractor(device="auto", use_moge=use_moge)
    state: Dict[str, Any] = {}

    def _run_pil(imgs: List[Image.Image]) -> Dict[str, Any]:
        ts = []
        for im in imgs:
            im_c = im.convert("RGB")
            if max(im_c.size) > 640:
                sc = 640.0 / max(im_c.size)
                im_c = im_c.resize((max(64, int(im_c.size[0] * sc) // 2 * 2), max(64, int(im_c.size[1] * sc) // 2 * 2)), Image.BICUBIC)
            arr = np.asarray(im_c, dtype=np.float32) / 255.0
            ts.append(torch.from_numpy(np.transpose(arr, (2, 0, 1))).unsqueeze(0))
        fields = ext.extract(ts)
        prev = _open_pbr_preview(fields, -0.4, 0.35, 0.72)
        state["fields"] = fields
        res = {
            "has_sample": True,
            "latency_ms": fields["latency_ms"],
            "translucency_score": fields["translucency_score"],
            "roughness_scalar": fields["roughness_scalar"],
            "res_hw": list(fields["shape_hw"]),
            "orig": _b64_jpg(ts[0][0]),
            "preview": _b64_jpg(prev[0]),
            "albedo": _b64_jpg(fields["albedo"][0]),
            "subsurface_u": _b64_jpg((fields["subsurface_u"][0] * 1.45).clamp(0, 1)),
            "normal": _b64_jpg((fields["normal"][0] * 0.5 + 0.5).clamp(0, 1)),
            "ao": _b64_jpg(fields["ao"][0].expand(3, -1, -1)),
        }
        state["last_payload"] = res
        return res

    if sample_path:
        sp = pathlib.Path(sample_path)
        if not sp.exists():
            raise FileNotFoundError(f"Sample image not found: {sp}")
        _run_pil([Image.open(sp).convert("RGB")])

    class H(BaseHTTPRequestHandler):
        MAX_UPLOAD_BYTES = 25 * 1024 * 1024  # 25 MB hard cap against memory DoS

        def log_message(self, fmt, *args):
            return

        def do_GET(self) -> None:
            if self.path == "/":
                raw = HTML_OPEN.encode("utf-8")
                self.send_response(200); self.send_header("Content-Type", "text/html; charset=utf-8"); self.send_header("Content-Length", str(len(raw))); self.end_headers(); self.wfile.write(raw)
                return
            if self.path == "/api/init":
                payload = state.get("last_payload", {"has_sample": False})
                raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self.send_response(200); self.send_header("Content-Type", "application/json; charset=utf-8"); self.send_header("Content-Length", str(len(raw))); self.end_headers(); self.wfile.write(raw)
                return
            if self.path == "/api/download_zip" and "fields" in state:
                buf = io.BytesIO()
                with tempfile.TemporaryDirectory() as td:
                    files = save_pbr_sss_bundle(state["fields"], td, write_blender_script=True)
                    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
                        for fp in files.values():
                            p = pathlib.Path(fp)
                            zf.write(p, arcname=p.name)
                data = buf.getvalue()
                self.send_response(200); self.send_header("Content-Type", "application/zip"); self.send_header("Content-Disposition", "attachment; filename=physmat_5ch_pbr_sss.zip"); self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)
                return
            self.send_response(404); self.end_headers()

        def do_POST(self) -> None:
            if self.path == "/api/extract":
                n = int(self.headers.get("Content-Length", "0"))
                if n <= 0 or n > self.MAX_UPLOAD_BYTES:
                    self.send_response(413); self.end_headers()
                    return
                try:
                    body = json.loads(self.rfile.read(n).decode("utf-8"))
                    imgs = [Image.open(io.BytesIO(base64.b64decode(b.split(",", 1)[-1]))).convert("RGB") for b in body.get("images", [])[:4]]
                    if not imgs:
                        self.send_response(400); self.end_headers()
                        return
                    raw = json.dumps(_run_pil(imgs), ensure_ascii=False).encode("utf-8")
                    self.send_response(200); self.send_header("Content-Type", "application/json; charset=utf-8"); self.send_header("Content-Length", str(len(raw))); self.end_headers(); self.wfile.write(raw)
                except Exception:
                    self.send_response(400); self.end_headers()
                return
            self.send_response(404); self.end_headers()

    srv = ThreadingHTTPServer(("127.0.0.1", port), H)
    print(f"PhysMat-SSS Evaluation UI running at http://127.0.0.1:{port}", flush=True)
    srv.serve_forever()


def main() -> None:
    ap = argparse.ArgumentParser(description="PhysMat-SSS Local Open-Source Evaluation & Export Utility")
    ap.add_argument("--port", type=int, default=8780)
    ap.add_argument("--sample", type=str, default="", help="Optional path to a real local image to preload")
    ap.add_argument("--no-moge", action="store_true")
    args = ap.parse_args()
    run_open_demo(port=args.port, sample_path=args.sample or None, use_moge=not args.no_moge)


if __name__ == "__main__":
    main()
