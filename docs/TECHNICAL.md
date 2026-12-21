# Technical Documentation
## Modules
- `python/image_io.py` - validation (format, corruption, size cap), load/save.
  Internal format: uint8 NumPy, (H,W) gray or (H,W,3) RGB.
- `python/preprocessing.py` - resize, gray/RGB, normalisation, Gaussian/
  median/bilateral, histograms, Immerkaer noise estimate, brightness, sharpness.
- `python/denoising.py` / `enhancement.py` / `deblurring.py` - traditional
  methods + dispatch to AI. Unknown methods raise; AI never falls back silently.
- `python/model_manager.py` - registry of official weights (URL, source,
  licence), user-triggered download with size sanity check, SHA-256 helper,
  lazy cached loading, `torch.load(weights_only=True)`, strict state-dict
  match, CPU inference, overlap tiling (512 px tiles) to bound memory.
- `python/metrics.py` - MSE/PSNR/SSIM (scikit-image, NumPy fallback),
  optional LPIPS; shape mismatch raises instead of inventing a score.
- `python/pipeline.py` - single entry point `run_restoration(...)` returning
  image, time, stats, optional quality; `save_result` writes outputs + history.
- `models/dncnn/dncnn_model.py` - DnCNN written weight-compatible with the
  authors' KAIR release (BN merged → Conv+ReLU residual blocks; `model.0`,
  `model.2`, ... naming; 20 layers colour-blind, 17 layers gray σ=25).
- `models/zero_dce/zero_dce_model.py` - DCE-Net weight-compatible with the
  official Epoch99.pth (`e_conv1..e_conv7`, 32 features, 24 curve params,
  8 curve iterations `x + A(x²−x)`).
- `app.py` - Streamlit UI; every page wrapped so one failure cannot crash
  the app; original upload never modified.

## Why these pretrained weights
Training DnCNN/Zero-DCE from scratch needs datasets + GPU time; the semester
goal is correct integration and evaluation. Official author weights are used
with attribution and licence notes. `notebooks/train_dncnn_colab.ipynb`
shows the optional training path (synthetic AWGN on BSDS500 patches) for
Google Colab if a self-trained model is required.

## Deep deblurring extension point
Add a model spec to `MODEL_REGISTRY`, an architecture file under
`models/deblur/`, and a `deblur` dispatch branch - the pipeline/UI already
support a fourth AI method. Candidate: NAFNet (needs care to keep CPU cost
acceptable) - not bundled because available weights are large/slow on CPU.

## Error handling
Invalid format/corrupt/empty/oversized uploads, missing weights, missing
PyTorch/OpenCV, metric shape mismatch and processing failures all produce
user-readable messages; the app keeps running.
