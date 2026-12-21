# User Manual
1. **Dashboard** - project overview, quick upload, AI model status with
   download buttons, recent activity.
2. **Image Restoration** - upload, image info, brightness/noise/sharpness
   analysis, preprocessing previews, histogram, optional resize, optional
   clean reference upload.
3. **Image Denoising** - pick Median/Gaussian/Bilateral/NLM/**DnCNN**, adjust
   parameters, Run. Compare-all expander shows every method side by side.
4. **Low-Light Enhancement** - brightness analysis, Gamma/HE/CLAHE/
   Brightness-Contrast/**Zero-DCE**.
5. **Image Deblurring** - Wiener (Gaussian/motion PSF) or unsharp masking.
   The "simulate blur" expander creates a blurred copy with known ground
   truth so deblurring PSNR/SSIM are valid.
6. **Image Comparison** - before/after slider, side-by-side, zoom crop,
   histograms, save comparison.
7. **Quality Evaluation** - MSE/PSNR/SSIM (optional LPIPS) vs your clean
   reference. No reference = no metrics, by design.
8. **MATLAB Implementation** - export input for MATLAB, upload MATLAB output,
   view MATLAB source. Integration is manual (documented, not faked).
9. **Documentation / About** - in-app docs, datasets, licences.

Tips: check estimated noise sigma before denoising; use median for
salt-and-pepper; if mean brightness > 120, Zero-DCE may over-enhance;
download restored PNGs or save them to `outputs/` (logged in history.json).
