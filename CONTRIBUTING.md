# Contributing

Thanks for your interest in the Hybrid AI-Based Image Restoration System.

## Setup
```bash
python -m venv .venv
pip install -r requirements.txt
python download_weights.py
```

## Run
```bash
streamlit run app.py        # dashboard, http://localhost:8501
python flask_app.py         # Flask UI + API, http://localhost:5000
```

## Tests
```bash
python -m pytest tests/ -q
```
Please make sure all tests pass before opening a pull request.

## Ground rules
- AI methods must run real pretrained inference - never label a traditional
  filter as AI.
- PSNR/SSIM may only be reported against a clean reference image.
- Do not commit model weights, datasets, or generated outputs.
