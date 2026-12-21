# Hybrid AI-Based Image Restoration System
### Using Deep Learning and Traditional Digital Image Processing Techniques

BS Data Science semester project by **Muhammad Aiz** & **Suhaib Zafar**. A CPU-friendly Streamlit
application that restores poor-quality images through **denoising**,
**low-light enhancement** and **deblurring**, combining traditional DIP
algorithms with real pretrained deep-learning models:

| Task | Traditional DIP | AI (pretrained, CPU inference) |
|---|---|---|
| Denoising | Median, Gaussian, Bilateral, Non-Local Means | **DnCNN** (Zhang et al., IEEE TIP 2017) |
| Low-light enhancement | Gamma, Histogram Equalization, CLAHE, Brightness/Contrast | **Zero-DCE** (Guo et al., CVPR 2020) |
| Deblurring | Wiener deconvolution (Gaussian/motion PSF), Unsharp masking | - (classical only; limits documented) |

> **Honesty rules built into the code:** AI methods run actual pretrained
> DnCNN/Zero-DCE inference. If weights are missing, the app says so and
> offers the official download - it never substitutes a median filter/CLAHE
> and labels it "AI". PSNR/SSIM are computed only against a clean reference
> of the same scene supplied by the user.

## Quick start (Windows)
```bat
run_windows.bat
```
This creates a virtual environment, installs CPU PyTorch + dependencies,
downloads the official model weights, and launches the dashboard.

## Quick start (manual, any OS)
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate     Linux/macOS: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python download_weights.py     # official DnCNN + Zero-DCE pretrained weights
streamlit run app.py
```
Then open http://localhost:8501

**Flask version:** `python flask_app.py` -> http://localhost:5000 (same backend + JSON API; deploy with `render.yaml` / `Procfile` / `Dockerfile` - see `docs/DEPLOYMENT.md`).

## Try it without your own photos
```bash
python scripts/make_samples.py   # synthetic scene + noisy/dark/blurred versions
python scripts/evaluate.py       # measured MSE/PSNR/SSIM/time for every method
python -m pytest tests/ -v       # test suite
```

## Features
- Upload JPG/JPEG/PNG/BMP (drag-and-drop), preview, dimensions, file size,
  RGB + grayscale; original file never modified.
- Preprocessing preview: grayscale, Gaussian/median/bilateral, histogram,
  noise-sigma estimate (Immerkaer), brightness/sharpness analysis, resize.
- Denoising / enhancement / deblurring pages with parameter controls,
  processing time, before/after, histograms, PNG download, save-to-outputs.
- Method comparison (all denoisers side by side, with PSNR if reference given).
- Comparison page: interactive before/after slider, side-by-side, zoom crop,
  histogram comparison, save comparison image.
- Quality evaluation: MSE, PSNR, SSIM (+ optional LPIPS) against a clean
  reference only; clear message when no reference is available.
- MATLAB implementation in `matlab/` (standalone) with a documented manual
  export/import workflow in the app - no fake "automatic MATLAB integration".
- Model management: lazy loading, caching, `weights_only=True` + strict
  state-dict verification, tiling for large images, batch size 1, CPU-first.

## Project structure
```
AI_Image_Restoration/
├── app.py                  # Streamlit dashboard (10 pages)
├── download_weights.py     # official pretrained weights downloader
├── requirements.txt
├── frontend/styles.css
├── backend/README.md       # backend = python/ package
├── python/                 # image_io, preprocessing, denoising, enhancement,
│                           # deblurring, metrics, model_manager, pipeline
├── models/
│   ├── dncnn/              # dncnn_model.py + weights (downloaded)
│   └── zero_dce/           # zero_dce_model.py + Epoch99.pth (downloaded)
├── matlab/                 # main.m + 5 function files
├── data/                   # original/ noisy/ low_light/ ground_truth/ test/
├── outputs/                # denoised/ enhanced/ deblurred/ comparisons/
├── notebooks/              # demo + optional Colab training notebook
├── scripts/                # make_samples.py, evaluate.py
├── tests/                  # pytest suite
└── docs/                   # installation, user manual, technical, datasets,
                            # model licences, report outline
```

## Datasets (download manually - never auto-downloaded)
- **SIDD** (denoising): https://abdokamel.github.io/sidd/
- **LOL** (low-light): https://daooshee.github.io/BMVC2018website/
- **BSDS500**: https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/resources.html

See `docs/DATASETS.md` for organisation and train/val/test splitting.

## Model setup & licences
`python download_weights.py` fetches, from the original authors only:
- `dncnn_color_blind.pth`, `dncnn_25.pth` - KAIR release (Kai Zhang et al.)
- `Epoch99.pth` - official Zero-DCE repo (Guo, Li et al.), **CC BY-NC 4.0,
  academic/non-commercial use only**

Details: `docs/MODEL_LICENSES.md`.

## MATLAB setup
Open MATLAB (Image Processing Toolbox), `cd matlab`, run `main`. It works
standalone on a synthetic test image, or on `matlab_input.png` exported from
the Python app, and writes `outputs/matlab_*.png`.

## System architecture
```
Upload → validation (image_io) → analysis (noise/brightness/sharpness)
       → task page → pipeline.run_restoration
            ├─ traditional DIP (OpenCV/SciPy/NumPy)
            └─ AI inference (model_manager → DnCNN / Zero-DCE, CPU, tiled)
       → comparison + histograms → optional metrics vs reference → download/save
```

## Algorithms (summary)
- **DnCNN**: 17/20-layer residual CNN with batch-norm (merged in released
  weights); predicts the noise map, clean = noisy − noise. Blind colour model
  + grayscale σ=25 model.
- **Zero-DCE**: 7-layer DCE-Net (~79K params) estimates 24 pixel-wise curve
  parameters; light-enhancement curve `x + A(x²−x)` applied 8 times.
  Zero-reference trained (no paired data).
- **Wiener deconvolution**: frequency-domain `H*/(|H|²+K)` with Gaussian or
  motion PSF. Needs an approximately correct PSF - see Limitations.

## Performance evaluation
Measured on the bundled synthetic benchmark (512x512 scene, known ground
truth; CPU inference; full table in `outputs/evaluation_results.csv`,
regenerate with `python scripts/evaluate.py`):

| Task | Input PSNR | Best traditional | AI model |
|---|---|---|---|
| Gaussian noise sigma=25 | 20.30 dB | Bilateral 31.34 dB / NLM SSIM 0.871 | **DnCNN 31.46 dB, SSIM 0.947** |
| Grayscale noise sigma=25 | 20.20 dB | - | **DnCNN (gray) 35.41 dB, SSIM 0.953** |
| Low-light | 8.07 dB | Gamma 14.97 dB, CLAHE 9.76 dB | **Zero-DCE 19.03 dB, SSIM 0.903** |
| Salt-and-pepper | - | **Median 32.43 dB** (use this, not DnCNN) | - |
| Gaussian blur | - | Wiener 25.22 dB, SSIM 0.902 | - |

Pretrained weights are bundled in this copy (downloaded from the official
author releases; SHA-256 recorded in docs/MODEL_LICENSES.md).
For report-grade numbers, repeat on SIDD/LOL/BSDS500 subsets using the same
pipeline - do not copy paper numbers as your own results.

## Limitations
- DnCNN is trained for Gaussian noise; heavy real-world/Poisson noise and
  JPEG artefacts are only partially handled. Salt-and-pepper → median filter.
- Zero-DCE can over-enhance already-bright images; check mean brightness first.
- Classical deblurring needs a correct PSF and amplifies noise if K is too
  small; severe/spatially-varying blur needs a deep model (future work).
- CPU inference: DnCNN on a 512×512 image takes seconds, not milliseconds;
  large images are tiled and can be downscaled in the UI.
- MATLAB integration is a manual export/import workflow (MATLAB Engine not assumed).

## Future improvements
- Deep deblurring (NAFNet/DeblurGAN) with a lightweight CPU model.
- Fine-tune DnCNN on SIDD; train Zero-DCE++ for faster inference.
- Batch processing, REST API, ONNX export for MATLAB Deep Learning Toolbox.


## Authors
- **Muhammad Aiz** ([@aiz011](https://github.com/aiz011))
- **Suhaib Zafar**

## Repository structure
```text
app.py                  Streamlit dashboard (10 pages)
flask_app.py            Flask web UI + JSON API
python/                 Shared backend (I/O, preprocessing, denoising,
                        enhancement, deblurring, metrics, model manager)
models/                 DnCNN and Zero-DCE architectures (weights are
                        downloaded from official sources, not committed)
matlab/                 Standalone MATLAB implementation
tests/                  Automated tests (32 passed, 1 skipped)
scripts/                Sample generation and benchmark evaluation
notebooks/              Demo and DnCNN training notebooks
docs/                   Installation, user manual, technical notes,
                        datasets, model licences, deployment, report outline
video/                  Urdu narration script and video builder
outputs/evaluation_results.csv   Measured synthetic benchmark results
```

## Licence
Project code is released under the MIT Licence (see `LICENSE`).
Pretrained model weights are **not** included in this repository and remain
under their original licences (see `docs/MODEL_LICENSES.md`); in particular
Zero-DCE weights are CC BY-NC 4.0, for academic/non-commercial use.
