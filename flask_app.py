"""Flask deployment of the Hybrid AI-Based Image Restoration System.

Same backend as the Streamlit app (``python/`` package: traditional DIP +
real DnCNN / Zero-DCE pretrained inference on CPU), served as a Flask web
app with a small JSON API - suitable for Render, Railway, Fly.io, a VPS or
Docker (see docs/DEPLOYMENT.md).

Run locally:   python flask_app.py            -> http://localhost:5000
Production:    gunicorn -w 1 -b 0.0.0.0:$PORT flask_app:app
               (1 worker: AI models are cached in-process; scale with
               threads, not workers, to avoid duplicating model memory.)
"""
from __future__ import annotations

import base64
import os
import sys
from pathlib import Path

from flask import Flask, jsonify, render_template_string, request

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from python import model_manager, pipeline, preprocessing as pre
from python.image_io import (ImageValidationError, format_file_size,
                             image_to_png_bytes, load_image_bytes)
from python.metrics import MetricError

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024  # 50 MB upload cap

# Whitelisted numeric parameters accepted from the form/API.
PARAM_TYPES = {
    "kernel_size": int, "sigma": float, "diameter": int,
    "sigma_color": float, "sigma_space": float, "strength": float,
    "gamma": float, "clip_limit": float, "tile_grid": int,
    "brightness": float, "contrast": float, "k": float,
    "length": int, "angle": float, "amount": float,
}


def _b64(array) -> str:
    return base64.b64encode(image_to_png_bytes(array)).decode()


@app.get("/health")
def health():
    return jsonify(status="ok", models=[
        {"name": s["name"], "weights_present": s["weights_present"]}
        for s in model_manager.all_model_status()])


@app.get("/api/methods")
def methods():
    return jsonify({task: methods for task, methods in pipeline.TASK_METHODS.items()})


@app.get("/api/status")
def status():
    return jsonify(models=model_manager.all_model_status(),
                   history_count=len(pipeline.load_history()))


@app.post("/api/analyze")
def analyze():
    """Brightness / noise / sharpness analysis of an uploaded image."""
    upload = request.files.get("image")
    if upload is None:
        return jsonify(error="No image uploaded (form field 'image')."), 400
    try:
        loaded = load_image_bytes(upload.read(), upload.filename or "image.png")
    except ImageValidationError as exc:
        return jsonify(error=str(exc)), 400
    stats = pre.brightness_stats(loaded.array)
    return jsonify(
        filename=loaded.filename, dimensions=loaded.dimensions,
        file_size=format_file_size(loaded.file_size_bytes),
        mean_brightness=round(stats["mean_brightness"], 1),
        is_low_light=stats["is_low_light"],
        estimated_noise_sigma=round(pre.estimate_noise_sigma(loaded.array), 2),
        sharpness=round(pre.sharpness(loaded.array), 1),
    )


@app.post("/api/restore")
def restore():
    """Restore an image. Form fields: image (file), task, method,
    optional reference (clean ground-truth file for PSNR/SSIM),
    optional numeric method parameters (see PARAM_TYPES)."""
    upload = request.files.get("image")
    if upload is None:
        return jsonify(error="No image uploaded (form field 'image')."), 400
    task = request.form.get("task", "denoising")
    method = request.form.get("method", "dncnn")
    params = {}
    for name, caster in PARAM_TYPES.items():
        raw = request.form.get(name)
        if raw not in (None, ""):
            try:
                params[name] = caster(raw)
            except ValueError:
                return jsonify(error=f"Parameter '{name}' must be a number."), 400
    try:
        loaded = load_image_bytes(upload.read(), upload.filename or "image.png")
        reference = None
        ref_upload = request.files.get("reference")
        if ref_upload is not None and ref_upload.filename:
            reference = load_image_bytes(ref_upload.read(), ref_upload.filename).array
        # Bound CPU cost on shared hosting: downscale very large images.
        array, resized = pre.resize_max_side(loaded.array, 1600)
        if reference is not None and resized:
            reference, _ = pre.resize_max_side(reference, 1600)
        result = pipeline.run_restoration(array, task, method,
                                          reference=reference, **params)
    except ImageValidationError as exc:
        return jsonify(error=str(exc)), 400
    except model_manager.ModelWeightsMissing as exc:
        return jsonify(error=str(exc)), 503
    except (MetricError, ValueError, RuntimeError) as exc:
        return jsonify(error=str(exc)), 400

    payload = {
        "task": result.task, "method": result.method,
        "method_label": result.method_label,
        "processing_time_seconds": round(result.processing_time_seconds, 3),
        "input_stats": {k: (round(v, 3) if isinstance(v, float) else v)
                        for k, v in result.input_stats.items()},
        "output_stats": {k: (round(v, 3) if isinstance(v, float) else v)
                         for k, v in result.output_stats.items()},
        "original_png_base64": _b64(array),
        "restored_png_base64": _b64(result.image),
        "quality_vs_reference": None,
    }
    if result.quality is not None:
        payload["quality_vs_reference"] = {
            "mse": round(result.quality.mse, 4),
            "psnr_db": round(result.quality.psnr_db, 2),
            "ssim": round(result.quality.ssim, 4),
        }
    return jsonify(payload)


@app.errorhandler(413)
def too_large(_error):
    return jsonify(error="Upload too large (max 50 MB)."), 413


INDEX_HTML = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Hybrid AI-Based Image Restoration System</title>
<style>
 body{font-family:'Segoe UI',system-ui,sans-serif;margin:0;background:#f4f7f9;color:#16303a}
 header{background:linear-gradient(120deg,#0b2a4a,#0e7c86);color:#fff;padding:1.6rem}
 header h1{margin:0 0 .3rem;font-size:1.6rem} header p{margin:0;color:#d7eef2}
 main{max-width:1080px;margin:1.2rem auto;padding:0 1rem}
 .card{background:#fff;border:1px solid #d8e2e8;border-radius:14px;padding:1.1rem;margin-bottom:1rem}
 label{font-weight:600;display:block;margin:.7rem 0 .3rem}
 select,input{width:100%;padding:.55rem;border:1px solid #b9cbd4;border-radius:8px;box-sizing:border-box}
 button{background:#0e7c86;color:#fff;border:0;border-radius:9px;padding:.75rem 1.4rem;
        font-size:1rem;cursor:pointer;margin-top:1rem}
 button:disabled{opacity:.55} .row{display:grid;grid-template-columns:1fr 1fr;gap:1rem}
 @media(max-width:720px){.row{grid-template-columns:1fr}}
 img.result{width:100%;border-radius:10px;border:1px solid #d8e2e8}
 .metric{display:inline-block;background:#eef6f8;border-radius:9px;padding:.5rem .8rem;margin:.25rem}
 #error{color:#b00020;white-space:pre-wrap} .small{font-size:.87rem;color:#55707c}
</style></head><body>
<header><h1>Hybrid AI-Based Image Restoration System</h1>
<p>DnCNN denoising + Zero-DCE low-light enhancement + traditional DIP. Real pretrained
inference on CPU. PSNR/SSIM only against a clean reference you supply.</p></header>
<main>
 <div class="card">
  <label>Image (JPG, JPEG, PNG, BMP)</label>
  <input type="file" id="image" accept=".jpg,.jpeg,.png,.bmp">
  <div class="row"><div><label>Task</label><select id="task"></select></div>
  <div><label>Method</label><select id="method"></select></div></div>
  <label>Clean reference image (optional - enables PSNR/SSIM)</label>
  <input type="file" id="reference" accept=".jpg,.jpeg,.png,.bmp">
  <button id="run">Restore image</button>
  <p class="small" id="status"></p><p id="error"></p>
 </div>
 <div class="card" id="output" style="display:none">
  <div id="metrics"></div>
  <div class="row">
   <figure><img class="result" id="before"><figcaption>Original</figcaption></figure>
   <figure><img class="result" id="after"><figcaption id="afterLabel">Restored</figcaption></figure>
  </div>
  <a id="download" download="restored.png"><button type="button">Download restored PNG</button></a>
 </div>
 <div class="card"><h3>AI model status</h3><div id="models" class="small">Loading...</div></div>
</main>
<script>
let METHODS = {};
async function init(){
  METHODS = await (await fetch('/api/methods')).json();
  const taskSel = document.getElementById('task');
  Object.keys(METHODS).forEach(t => taskSel.add(new Option(t, t)));
  taskSel.onchange = fillMethods; fillMethods();
  const st = await (await fetch('/api/status')).json();
  document.getElementById('models').innerHTML = st.models.map(m =>
    `${m.weights_present ? '✅' : '⬇️'} <b>${m.name}</b> - ${m.description}<br>
     <span>${m.source} | ${m.licence}</span>`).join('<br><br>');
}
function fillMethods(){
  const task = document.getElementById('task').value;
  const sel = document.getElementById('method'); sel.innerHTML = '';
  Object.entries(METHODS[task]).forEach(([k,v]) => sel.add(new Option(v, k)));
}
document.getElementById('run').onclick = async () => {
  const img = document.getElementById('image').files[0];
  const err = document.getElementById('error'); err.textContent = '';
  if(!img){ err.textContent = 'Please choose an image first.'; return; }
  const btn = document.getElementById('run'); btn.disabled = true;
  document.getElementById('status').textContent =
    'Processing on CPU... (first AI run also downloads official weights)';
  const form = new FormData();
  form.append('image', img);
  form.append('task', document.getElementById('task').value);
  form.append('method', document.getElementById('method').value);
  const ref = document.getElementById('reference').files[0];
  if(ref) form.append('reference', ref);
  try{
    const res = await fetch('/api/restore', {method:'POST', body:form});
    const data = await res.json();
    if(!res.ok) throw new Error(data.error || 'Processing failed');
    document.getElementById('output').style.display = 'block';
    document.getElementById('before').src = 'data:image/png;base64,' + data.original_png_base64;
    const after = 'data:image/png;base64,' + data.restored_png_base64;
    document.getElementById('after').src = after;
    document.getElementById('download').href = after;
    document.getElementById('afterLabel').textContent = data.method_label;
    let m = `<span class="metric">Time: ${data.processing_time_seconds}s</span>
      <span class="metric">Brightness: ${data.input_stats.mean_brightness.toFixed(0)}
        → ${data.output_stats.mean_brightness.toFixed(0)}</span>
      <span class="metric">Sharpness: ${data.input_stats.sharpness_laplacian_variance.toFixed(0)}
        → ${data.output_stats.sharpness_laplacian_variance.toFixed(0)}</span>`;
    if(data.quality_vs_reference){
      const q = data.quality_vs_reference;
      m += `<span class="metric">PSNR: ${q.psnr_db} dB</span>
            <span class="metric">SSIM: ${q.ssim}</span>
            <span class="metric">MSE: ${q.mse}</span>`;
    } else {
      m += `<span class="metric">No reference supplied - PSNR/SSIM not calculated</span>`;
    }
    document.getElementById('metrics').innerHTML = m;
    document.getElementById('status').textContent = 'Done.';
  }catch(e){ err.textContent = e.message; document.getElementById('status').textContent=''; }
  btn.disabled = false;
};
init();
</script></body></html>"""


@app.get("/")
def index():
    return render_template_string(INDEX_HTML)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    app.run(host="0.0.0.0", port=port, debug=False)
