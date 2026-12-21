"""Hybrid AI-Based Image Restoration System - Streamlit dashboard.

Run:  streamlit run app.py
Traditional DIP methods always work. AI methods (DnCNN, Zero-DCE) run real
pretrained-model inference on CPU and clearly report if weights are missing.
"""
from __future__ import annotations

import base64
import io
import sys
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from python import deblurring, denoising, enhancement, model_manager, pipeline, preprocessing as pre
from python.image_io import (ImageValidationError, format_file_size, image_to_png_bytes,
                             load_image_bytes)
from python.metrics import MetricError, evaluate

st.set_page_config(page_title="AI Image Restoration System", layout="wide",
                   initial_sidebar_state="expanded")

CSS_PATH = ROOT / "frontend" / "styles.css"
if CSS_PATH.exists():
    st.markdown(f"<style>{CSS_PATH.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)

PAGES = ["Dashboard", "Image Restoration", "Image Denoising", "Low-Light Enhancement",
         "Image Deblurring", "Image Comparison", "Quality Evaluation",
         "MATLAB Implementation", "Documentation", "About Project"]


# --------------------------------------------------------------------- state
def init_state() -> None:
    st.session_state.setdefault("image", None)          # LoadedImage
    st.session_state.setdefault("reference", None)      # LoadedImage (ground truth)
    st.session_state.setdefault("results", {})          # task -> RestorationResult
    st.session_state.setdefault("last_result", None)


def upload_widget(key: str, label: str):
    uploaded = st.file_uploader(label, type=["jpg", "jpeg", "png", "bmp"], key=key)
    if uploaded is None:
        return None
    try:
        return load_image_bytes(uploaded.getvalue(), uploaded.name)
    except ImageValidationError as exc:
        st.error(str(exc))
        return None


def show_image_info(loaded) -> None:
    st.caption(f"**{loaded.filename}** - {loaded.dimensions} - "
               f"{format_file_size(loaded.file_size_bytes)} - original mode: {loaded.original_mode}")


def histogram_chart(array: np.ndarray, title: str) -> None:
    import plotly.graph_objects as go
    fig = go.Figure()
    colours = {"gray": "#888888", "R": "#e74c3c", "G": "#27ae60", "B": "#2980b9"}
    for name, hist in pre.histogram(array).items():
        fig.add_trace(go.Scatter(x=list(range(256)), y=hist, name=name,
                                 line=dict(color=colours.get(name, "#333333"), width=1.5),
                                 fill="tozeroy", opacity=0.55))
    fig.update_layout(title=title, xaxis_title="Intensity (0-255)", yaxis_title="Pixels",
                      height=300, margin=dict(l=40, r=20, t=45, b=40),
                      legend=dict(orientation="h"))
    st.plotly_chart(fig, use_container_width=True)


def model_status_panel() -> None:
    st.subheader("AI model status")
    for status in model_manager.all_model_status():
        col1, col2 = st.columns([3, 1])
        with col1:
            icon = "✅" if status["weights_present"] else "⬇️"
            st.markdown(f"{icon} **{status['name']}** - {status['description']}")
            st.caption(f"Source: {status['source']} | Licence: {status['licence']}")
            if status["weights_present"]:
                st.caption(f"Weights: `{Path(status['weights_path']).name}` "
                           f"({status['weights_size_mb']} MB)"
                           + (" - loaded in memory" if status["loaded_in_memory"] else ""))
            else:
                st.caption("Weights not downloaded yet. AI inference for this model is "
                           "unavailable until you download them - no filter is substituted.")
        with col2:
            if not status["weights_present"]:
                if st.button("Download weights", key=f"dl_{status['key']}"):
                    with st.spinner(f"Downloading {status['name']} from the official source..."):
                        try:
                            path = model_manager.download_model(status["key"])
                            st.success(f"Downloaded to {path.name}")
                            st.rerun()
                        except Exception as exc:  # shown to user, app keeps running
                            st.error(str(exc))
    if not model_manager.torch_available():
        st.warning("PyTorch is not installed in this environment, so AI inference cannot run. "
                   "Install the CPU build: `pip install torch --index-url "
                   "https://download.pytorch.org/whl/cpu`")


def require_image() -> bool:
    if st.session_state.image is None:
        st.info("Upload an image first (Dashboard or Image Restoration page).")
        loaded = upload_widget("inline_upload", "Upload an image (JPG, JPEG, PNG, BMP)")
        if loaded is not None:
            st.session_state.image = loaded
            st.rerun()
        return False
    return True


def reference_widget() -> None:
    with st.expander("Clean reference image (optional - enables PSNR / SSIM)"):
        st.caption("Upload the clean ground-truth version of the *same scene*. "
                   "Without it, PSNR/SSIM are not calculated - they would be meaningless.")
        loaded = upload_widget("reference_upload", "Reference / ground-truth image")
        if loaded is not None:
            st.session_state.reference = loaded
        if st.session_state.reference is not None:
            show_image_info(st.session_state.reference)
            if st.button("Remove reference"):
                st.session_state.reference = None
                st.rerun()


def result_panel(task: str) -> None:
    result = st.session_state.results.get(task)
    if result is None:
        return
    original = st.session_state.image.array
    col1, col2 = st.columns(2)
    with col1:
        st.image(original, caption="Original", use_container_width=True)
    with col2:
        st.image(result.image, caption=f"Restored - {result.method_label}",
                 use_container_width=True)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Processing time", f"{result.processing_time_seconds:.2f} s")
    m2.metric("Mean brightness", f"{result.input_stats['mean_brightness']:.0f} → "
              f"{result.output_stats['mean_brightness']:.0f}")
    m3.metric("Sharpness (Lap. var.)", f"{result.input_stats['sharpness_laplacian_variance']:.0f} → "
              f"{result.output_stats['sharpness_laplacian_variance']:.0f}")
    m4.metric("Est. noise sigma", f"{result.input_stats['estimated_noise_sigma']:.1f} → "
              f"{result.output_stats['estimated_noise_sigma']:.1f}")
    if result.quality is not None:
        st.subheader("Quality vs clean reference")
        st.table(result.quality.as_rows())
    elif st.session_state.reference is None:
        st.caption("No clean reference supplied, so PSNR/SSIM were not calculated.")
    col_a, col_b = st.columns(2)
    with col_a:
        st.download_button("Download restored image (PNG)",
                           data=image_to_png_bytes(result.image),
                           file_name=f"restored_{task}_{result.method}.png",
                           mime="image/png")
    with col_b:
        if st.button("Save to outputs/ folder", key=f"save_{task}"):
            path = pipeline.save_result(result, st.session_state.image.filename)
            st.success(f"Saved to {path.relative_to(ROOT)} and logged in outputs/history.json")
    with st.expander("Before / after histograms"):
        c1, c2 = st.columns(2)
        with c1:
            histogram_chart(original, "Original histogram")
        with c2:
            histogram_chart(result.image, "Restored histogram")


def run_task(task: str, method: str, params: dict) -> None:
    reference = st.session_state.reference.array if st.session_state.reference else None
    try:
        with st.spinner("Processing on CPU..."):
            result = pipeline.run_restoration(st.session_state.image.array, task, method,
                                              reference=reference, **params)
    except model_manager.ModelWeightsMissing as exc:
        st.error(str(exc))
        model_status_panel()
        return
    except (MetricError, ValueError, RuntimeError) as exc:
        st.error(f"Processing failed: {exc}")
        return
    st.session_state.results[task] = result
    st.session_state.last_result = result
    st.success(f"Done in {result.processing_time_seconds:.2f} s with {result.method_label}.")


# --------------------------------------------------------------------- pages
def page_dashboard() -> None:
    st.markdown(
        '<div class="hero"><h1>Hybrid AI-Based Image Restoration System</h1>'
        "<p>Deep learning (DnCNN denoising, Zero-DCE low-light enhancement) combined with "
        "traditional Digital Image Processing - denoising, enhancement and deblurring, "
        "with honest quality evaluation. CPU-friendly, no GPU required.</p></div>",
        unsafe_allow_html=True)
    history = pipeline.load_history()
    total_methods = sum(len(m) for m in pipeline.TASK_METHODS.values())
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Images processed (saved)", len(history))
    c2.metric("Restoration algorithms", total_methods)
    c3.metric("AI models", "DnCNN + Zero-DCE")
    c4.metric("Device", "CPU")
    st.subheader("Quick upload")
    loaded = upload_widget("dashboard_upload", "Drag & drop an image (JPG, JPEG, PNG, BMP)")
    if loaded is not None:
        st.session_state.image = loaded
    if st.session_state.image is not None:
        show_image_info(st.session_state.image)
        st.image(st.session_state.image.array, caption="Current image", width=420)
    st.subheader("Restoration tasks")
    cards = [
        ("Image Denoising", "Median, Gaussian, Bilateral, Non-Local Means and the "
         "pretrained DnCNN residual CNN."),
        ("Low-Light Enhancement", "Gamma, histogram equalization, CLAHE and the "
         "pretrained Zero-DCE curve-estimation network."),
        ("Image Deblurring", "Wiener deconvolution (Gaussian / motion PSF) and "
         "unsharp masking, with stated classical limits."),
    ]
    cols = st.columns(3)
    for col, (title, text) in zip(cols, cards):
        with col:
            st.markdown(f'<div class="task-card"><h3>{title}</h3><p>{text}</p></div>',
                        unsafe_allow_html=True)
    model_status_panel()
    if history:
        st.subheader("Recent processing activity")
        st.table([{k: entry.get(k, "") for k in
                   ("timestamp", "source_file", "task", "method_label",
                    "processing_time_seconds", "output_file")} for entry in history[-8:][::-1]])


def page_restoration() -> None:
    st.title("Image Restoration")
    loaded = upload_widget("main_upload", "Upload an image (JPG, JPEG, PNG, BMP)")
    if loaded is not None:
        st.session_state.image = loaded
        st.session_state.results = {}
    if not require_image():
        return
    img = st.session_state.image
    show_image_info(img)
    array = img.array
    stats = pre.brightness_stats(array)
    c1, c2, c3 = st.columns(3)
    c1.metric("Mean brightness", f"{stats['mean_brightness']:.0f} / 255")
    c2.metric("Estimated noise sigma", f"{pre.estimate_noise_sigma(array):.1f}")
    c3.metric("Sharpness (Lap. var.)", f"{pre.sharpness(array):.0f}")
    if stats["is_low_light"]:
        st.info("This image looks low-light (mean brightness < 90). "
                "Try Low-Light Enhancement with Zero-DCE or CLAHE.")
    st.image(array, caption="Uploaded image (original is never modified)", width=520)
    st.download_button("Download original (PNG)", data=image_to_png_bytes(array),
                       file_name=f"original_{Path(img.filename).stem}.png", mime="image/png")
    reference_widget()
    st.subheader("Preprocessing preview")
    st.caption("Effects of the preprocessing operations on your image.")
    previews = {
        "Grayscale": pre.to_grayscale(array),
        "Gaussian filter (5x5)": pre.gaussian_filter(array, 5, 1.0),
        "Median filter (5x5)": pre.median_filter(array, 5),
    }
    try:
        previews["Bilateral filter"] = pre.bilateral_filter(array)
    except RuntimeError as exc:
        st.warning(str(exc))
    cols = st.columns(len(previews))
    for col, (name, preview) in zip(cols, previews.items()):
        with col:
            st.image(preview, caption=name, use_container_width=True)
    histogram_chart(array, "Input histogram")
    max_side = st.slider("Resize longest side to (px) for faster CPU processing",
                         128, 2048, 1024, step=64)
    if st.button("Apply resize to working image"):
        resized, changed = pre.resize_max_side(array, max_side)
        if changed:
            st.session_state.image.array = resized
            st.success(f"Working image resized to {resized.shape[1]}x{resized.shape[0]}. "
                       "The uploaded original file on disk is untouched.")
            st.rerun()
        else:
            st.info("Image is already within that size.")


def page_denoising() -> None:
    st.title("Image Denoising")
    if not require_image():
        return
    show_image_info(st.session_state.image)
    st.caption(f"Estimated noise sigma: "
               f"{pre.estimate_noise_sigma(st.session_state.image.array):.1f} grey levels. "
               "DnCNN (colour-blind / gray sigma=25) handles Gaussian noise; "
               "the median filter is best for salt-and-pepper noise.")
    method = st.selectbox("Denoising algorithm", list(denoising.METHODS),
                          format_func=lambda k: denoising.METHODS[k])
    params: dict = {}
    if method == "median":
        params["kernel_size"] = st.select_slider("Kernel size", [3, 5, 7, 9], value=5)
    elif method == "gaussian":
        params["kernel_size"] = st.select_slider("Kernel size", [3, 5, 7, 9, 11], value=5)
        params["sigma"] = st.slider("Sigma", 0.1, 5.0, 1.0, 0.1)
    elif method == "bilateral":
        params["diameter"] = st.slider("Diameter", 3, 15, 9)
        params["sigma_color"] = st.slider("Sigma colour", 10.0, 200.0, 75.0)
        params["sigma_space"] = st.slider("Sigma space", 10.0, 200.0, 75.0)
    elif method == "nlm":
        params["strength"] = st.slider("Strength h (higher = smoother)", 1.0, 30.0, 10.0)
        st.caption("Non-Local Means is the slowest traditional method on CPU.")
    elif method == "dncnn":
        params["strength"] = st.slider("Blend with original (1.0 = full DnCNN output)",
                                       0.1, 1.0, 1.0, 0.05)
        status = model_manager.model_status(
            "dncnn_gray25" if st.session_state.image.is_grayscale else "dncnn_color")
        st.info(f"AI model: {status['name']} - weights "
                f"{'ready' if status['weights_present'] else 'NOT downloaded'} "
                f"({status['source']}).")
    reference_widget()
    if st.button("Run denoising", type="primary"):
        run_task("denoising", method, params)
    result_panel("denoising")
    with st.expander("Compare all denoising methods side by side"):
        if st.button("Run comparison (traditional + DnCNN if weights ready)"):
            cols = st.columns(3)
            array = st.session_state.image.array
            reference = st.session_state.reference.array if st.session_state.reference else None
            for i, key in enumerate(denoising.METHODS):
                with cols[i % 3]:
                    try:
                        res = pipeline.run_restoration(array, "denoising", key, reference=reference)
                        caption = f"{res.method_label} - {res.processing_time_seconds:.2f}s"
                        if res.quality:
                            caption += f" - PSNR {res.quality.psnr_db:.2f} dB"
                        st.image(res.image, caption=caption, use_container_width=True)
                    except Exception as exc:
                        st.warning(f"{denoising.METHODS[key]}: {exc}")


def page_enhancement() -> None:
    st.title("Low-Light Enhancement")
    if not require_image():
        return
    show_image_info(st.session_state.image)
    stats = pre.brightness_stats(st.session_state.image.array)
    c1, c2, c3 = st.columns(3)
    c1.metric("Mean brightness", f"{stats['mean_brightness']:.0f} / 255")
    c2.metric("Dark pixel ratio", f"{stats['dark_pixel_ratio']:.0%}")
    c3.metric("Low-light?", "Yes" if stats["is_low_light"] else "No")
    method = st.selectbox("Enhancement algorithm", list(enhancement.METHODS),
                          format_func=lambda k: enhancement.METHODS[k])
    params: dict = {}
    if method == "gamma":
        params["gamma"] = st.slider("Gamma (<1 brightens)", 0.1, 2.5, 0.5, 0.05)
    elif method == "clahe":
        params["clip_limit"] = st.slider("Clip limit", 0.5, 8.0, 2.0, 0.5)
        params["tile_grid"] = st.select_slider("Tile grid", [4, 8, 16], value=8)
    elif method == "brightness_contrast":
        params["brightness"] = st.slider("Brightness offset", -100.0, 100.0, 30.0)
        params["contrast"] = st.slider("Contrast factor", 0.5, 2.5, 1.2, 0.05)
    elif method == "zero_dce":
        status = model_manager.model_status("zero_dce")
        st.info(f"AI model: {status['name']} - weights "
                f"{'ready' if status['weights_present'] else 'NOT downloaded'} "
                f"({status['source']}; {status['licence']}).")
    reference_widget()
    if st.button("Run enhancement", type="primary"):
        run_task("enhancement", method, params)
    result_panel("enhancement")


def page_deblurring() -> None:
    st.title("Image Deblurring")
    st.warning("Classical deblurring needs an approximately correct blur kernel (PSF). "
               "It sharpens mild Gaussian/motion blur but cannot recover detail destroyed "
               "by severe blur - that needs a trained deep model (future work).")
    if not require_image():
        return
    show_image_info(st.session_state.image)
    method = st.selectbox("Deblurring algorithm", list(deblurring.METHODS),
                          format_func=lambda k: deblurring.METHODS[k])
    params: dict = {}
    if method == "wiener_gaussian":
        params["kernel_size"] = st.select_slider("Assumed PSF size", [5, 9, 15, 21, 31], value=15)
        params["sigma"] = st.slider("Assumed blur sigma", 0.5, 8.0, 3.0, 0.1)
        params["k"] = st.slider("Wiener K (noise/signal)", 0.0001, 0.1, 0.01, format="%.4f")
    elif method == "wiener_motion":
        params["length"] = st.slider("Motion length (px)", 3, 51, 15, step=2)
        params["angle"] = st.slider("Motion angle (degrees)", 0.0, 180.0, 0.0, 1.0)
        params["k"] = st.slider("Wiener K (noise/signal)", 0.0001, 0.1, 0.01, format="%.4f")
    elif method == "unsharp":
        params["amount"] = st.slider("Sharpening amount", 0.1, 4.0, 1.5, 0.1)
        params["sigma"] = st.slider("Blur sigma", 0.1, 5.0, 1.0, 0.1)
        params["kernel_size"] = st.select_slider("Kernel size", [3, 5, 7, 9], value=5)
    reference_widget()
    if st.button("Run deblurring", type="primary"):
        run_task("deblurring", method, params)
    result_panel("deblurring")
    with st.expander("Simulate blur (create a test image with known ground truth)"):
        blur_type = st.selectbox("Blur type", ["gaussian", "motion"])
        if st.button("Replace working image with blurred copy"):
            blurred = deblurring.simulate_blur(st.session_state.image.array, blur_type)
            st.session_state.reference = st.session_state.image  # original becomes GT
            from python.image_io import LoadedImage
            st.session_state.image = LoadedImage(
                array=blurred, filename=f"blurred_{st.session_state.image.filename}",
                file_size_bytes=0, original_mode="RGB")
            st.success("Blurred copy created; the sharp original is now the reference, "
                       "so PSNR/SSIM after deblurring are valid.")
            st.rerun()


def _b64_png(array: np.ndarray) -> str:
    return base64.b64encode(image_to_png_bytes(array)).decode()


def page_comparison() -> None:
    st.title("Image Comparison")
    if not require_image():
        return
    result = st.session_state.last_result
    if result is None:
        st.info("Run a restoration task first, or upload a second image to compare.")
        other = upload_widget("compare_upload", "Second image to compare with the original")
        if other is None:
            return
        restored, label = other.array, other.filename
    else:
        restored, label = result.image, result.method_label
    original = st.session_state.image.array
    st.caption(f"Original {original.shape[1]}x{original.shape[0]} vs "
               f"{label} {restored.shape[1]}x{restored.shape[0]}")
    mode = st.radio("Comparison mode", ["Before/after slider", "Side by side", "Zoom crop"],
                    horizontal=True)
    if mode == "Side by side":
        c1, c2 = st.columns(2)
        c1.image(original, caption="Original", use_container_width=True)
        c2.image(restored, caption=label, use_container_width=True)
    elif mode == "Zoom crop":
        h, w = original.shape[:2]
        size = st.slider("Crop size (px)", 32, max(64, min(h, w)), min(256, min(h, w)))
        x = st.slider("Crop left", 0, max(0, w - size), max(0, (w - size) // 2))
        y = st.slider("Crop top", 0, max(0, h - size), max(0, (h - size) // 2))
        c1, c2 = st.columns(2)
        c1.image(original[y:y + size, x:x + size], caption="Original (zoom)", width=420)
        c2.image(restored[y:y + size, x:x + size], caption=f"{label} (zoom)", width=420)
    else:
        # Interactive before/after slider (pure HTML/CSS/JS, no extra dependency)
        html = f"""
        <div style="position:relative;max-width:900px;margin:auto;overflow:hidden;border-radius:12px">
          <img src="data:image/png;base64,{_b64_png(restored)}" style="width:100%;display:block">
          <div id="before" style="position:absolute;inset:0;overflow:hidden;width:50%">
            <img src="data:image/png;base64,{_b64_png(original)}"
                 style="position:absolute;left:0;top:0;height:100%;max-width:none">
          </div>
          <input type="range" min="0" max="100" value="50"
                 style="position:absolute;left:0;bottom:10px;width:100%"
                 oninput="document.getElementById('before').style.width=this.value+'%'">
        </div>
        <p style="text-align:center" class="small-note">Left: original - Right: {label}. Drag the slider.</p>
        """
        st.components.v1.html(html, height=560)
    c1, c2 = st.columns(2)
    with c1:
        histogram_chart(original, "Original histogram")
    with c2:
        histogram_chart(restored, "Restored histogram")
    if st.button("Save side-by-side comparison to outputs/comparisons/"):
        left = Image.fromarray(original if original.ndim == 3 else np.stack([original] * 3, -1))
        right = Image.fromarray(restored if restored.ndim == 3 else np.stack([restored] * 3, -1))
        height = max(left.height, right.height)
        canvas = Image.new("RGB", (left.width + right.width, height), "white")
        canvas.paste(left, (0, 0))
        canvas.paste(right, (left.width, 0))
        out = ROOT / "outputs" / "comparisons" / "comparison.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(out)
        st.success(f"Saved to {out.relative_to(ROOT)}")
    st.download_button("Download restored image (PNG)", data=image_to_png_bytes(restored),
                       file_name="restored_comparison.png", mime="image/png")


def page_evaluation() -> None:
    st.title("Quality Evaluation")
    st.markdown("MSE, PSNR and SSIM are **reference-based**: they compare a restored image "
                "against the clean ground truth of the same scene. They are never calculated "
                "against an unrelated image.")
    reference_widget()
    result = st.session_state.last_result
    restored_upload = upload_widget("eval_restored", "Restored image to evaluate (or use last result)")
    restored = None
    if restored_upload is not None:
        restored = restored_upload.array
    elif result is not None:
        restored = result.image
        st.caption(f"Using last result: {result.method_label} ({result.task})")
    include_lpips = st.checkbox("Also compute LPIPS (optional, needs `pip install lpips`)")
    if st.button("Calculate metrics", type="primary"):
        if st.session_state.reference is None:
            st.error("No clean reference image supplied - PSNR/SSIM cannot be calculated honestly.")
            return
        if restored is None:
            st.error("No restored image yet. Run a restoration task or upload one.")
            return
        try:
            report = evaluate(st.session_state.reference.array, restored,
                              include_lpips=include_lpips)
        except MetricError as exc:
            st.error(str(exc))
            return
        c1, c2, c3 = st.columns(3)
        c1.metric("MSE", f"{report.mse:.2f}")
        c2.metric("PSNR (dB)", "inf" if np.isinf(report.psnr_db) else f"{report.psnr_db:.2f}")
        c3.metric("SSIM", f"{report.ssim:.4f}")
        if report.lpips is not None:
            st.metric("LPIPS", f"{report.lpips:.4f}")
        st.table(report.as_rows())
    history = pipeline.load_history()
    scored = [h for h in history if "quality_vs_reference" in h]
    if scored:
        st.subheader("Saved runs with reference metrics")
        st.table([{"method": h["method_label"], "task": h["task"],
                   **h["quality_vs_reference"],
                   "time_s": h["processing_time_seconds"]} for h in scored])


def page_matlab() -> None:
    st.title("MATLAB Implementation")
    st.markdown(
        "A standalone MATLAB implementation lives in the `matlab/` folder "
        "(`main.m`, `denoise_image.m`, `enhance_image.m`, `deblur_image.m`, "
        "`calculate_metrics.m`, `compare_results.m`) using the Image Processing Toolbox.\n\n"
        "**Integration is manual by design:** MATLAB Engine for Python is not assumed to be "
        "installed, so this app does not pretend to call MATLAB automatically. Workflow: "
        "export the input image below → run `main.m` in MATLAB → upload the MATLAB output "
        "here to view/compare it.")
    if st.session_state.image is not None:
        st.download_button("Export current image for MATLAB (PNG)",
                           data=image_to_png_bytes(st.session_state.image.array),
                           file_name="matlab_input.png", mime="image/png")
    matlab_out = upload_widget("matlab_output", "Upload a MATLAB-generated output image")
    if matlab_out is not None:
        show_image_info(matlab_out)
        if st.session_state.image is not None:
            c1, c2 = st.columns(2)
            c1.image(st.session_state.image.array, caption="Python input", use_container_width=True)
            c2.image(matlab_out.array, caption="MATLAB output", use_container_width=True)
        else:
            st.image(matlab_out.array, caption="MATLAB output", width=520)
    outputs_dir = ROOT / "outputs"
    matlab_files = sorted(outputs_dir.glob("matlab_*.*")) if outputs_dir.exists() else []
    if matlab_files:
        st.subheader("MATLAB outputs found in outputs/")
        for path in matlab_files:
            st.markdown(f"- `{path.name}`")
    with st.expander("View MATLAB source files"):
        for path in sorted((ROOT / "matlab").glob("*.m")):
            st.markdown(f"**{path.name}**")
            st.code(path.read_text(encoding="utf-8", errors="ignore"), language="matlab")


def page_documentation() -> None:
    st.title("Documentation")
    docs = {
        "README": ROOT / "README.md",
        "Installation guide": ROOT / "docs" / "INSTALLATION.md",
        "User manual": ROOT / "docs" / "USER_MANUAL.md",
        "Technical documentation": ROOT / "docs" / "TECHNICAL.md",
        "Datasets": ROOT / "docs" / "DATASETS.md",
        "Model licences": ROOT / "docs" / "MODEL_LICENSES.md",
        "Project report outline": ROOT / "docs" / "REPORT_OUTLINE.md",
    }
    choice = st.selectbox("Document", list(docs))
    path = docs[choice]
    if path.exists():
        st.markdown(path.read_text(encoding="utf-8"))
    else:
        st.warning(f"{path.name} not found.")


def page_about() -> None:
    st.title("About Project")
    st.markdown(
        "**Hybrid AI-Based Image Restoration System Using Deep Learning and Traditional "
        "Digital Image Processing Techniques**\n\n"
        "Individual semester project - BS Data Science.\n\n"
        "- **Denoising:** Median / Gaussian / Bilateral / Non-Local Means + **DnCNN** "
        "(Zhang et al., IEEE TIP 2017), pretrained weights from the authors' KAIR release.\n"
        "- **Low-light enhancement:** Gamma / Histogram Equalization / CLAHE + **Zero-DCE** "
        "(Guo et al., CVPR 2020), official Epoch99 pretrained snapshot, CC BY-NC 4.0.\n"
        "- **Deblurring:** Wiener deconvolution + unsharp masking (classical, limits stated).\n"
        "- **Evaluation:** MSE / PSNR / SSIM only against a user-supplied clean reference; "
        "LPIPS optional.\n"
        "- **MATLAB:** independent implementation in `matlab/` with a documented manual "
        "export/import workflow.\n\n"
        "Datasets for experiments (download instructions in `docs/DATASETS.md`): "
        "SIDD (denoising), LOL (low-light), BSDS500 (general). "
        "Nothing is downloaded automatically without your action.")
    model_status_panel()


def main() -> None:
    init_state()
    st.sidebar.title("AI Image Restoration")
    st.sidebar.caption("DnCNN + Zero-DCE + traditional DIP")
    page = st.sidebar.radio("Navigation", PAGES)
    st.sidebar.divider()
    if st.session_state.image is not None:
        st.sidebar.caption(f"Current image: {st.session_state.image.filename}")
        st.sidebar.image(st.session_state.image.array, use_container_width=True)
    for status in model_manager.all_model_status():
        st.sidebar.caption(f"{'✅' if status['weights_present'] else '⬇️'} {status['name']}")
    try:
        {
            "Dashboard": page_dashboard,
            "Image Restoration": page_restoration,
            "Image Denoising": page_denoising,
            "Low-Light Enhancement": page_enhancement,
            "Image Deblurring": page_deblurring,
            "Image Comparison": page_comparison,
            "Quality Evaluation": page_evaluation,
            "MATLAB Implementation": page_matlab,
            "Documentation": page_documentation,
            "About Project": page_about,
        }[page]()
    except Exception as exc:  # never crash the whole app on one operation
        st.error(f"Something went wrong on this page: {exc}")
        st.caption("Your uploaded original image has not been modified.")


if __name__ == "__main__":
    main()
