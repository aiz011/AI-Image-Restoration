# Installation Guide
## Requirements
- Windows 10/11 (or Linux/macOS), Python 3.10-3.12, 4 GB+ RAM, ~2 GB disk
  (CPU PyTorch is the largest dependency). No GPU, no paid APIs.
- Optional: MATLAB with Image Processing Toolbox; VS Code; Jupyter.

## Option A - one click (Windows)
Double-click `run_windows.bat`. First run creates `.venv`, installs CPU
PyTorch + `requirements.txt`, downloads model weights, launches Streamlit.

## Option B - manual
```bash
python -m venv .venv
.venv\Scripts\activate            # Windows
# source .venv/bin/activate       # Linux/macOS
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python download_weights.py
streamlit run app.py
```
Install CPU PyTorch **before** requirements.txt, otherwise pip may pull the
much larger CUDA build on Windows.

## Verify the installation
```bash
python scripts/make_samples.py
python scripts/evaluate.py        # AI rows appear only if weights downloaded
python -m pytest tests/ -v
```

## Troubleshooting
- **"Pretrained weights not downloaded"** - run `python download_weights.py`
  or use the Download button on the Dashboard. Check internet/firewall.
- **Slow AI inference** - resize the working image (Image Restoration page)
  to ≤1024 px; DnCNN is the heaviest model.
- **OpenCV import error** - `pip install opencv-python-headless`.
- **Port 8501 busy** - `streamlit run app.py --server.port 8502`.
