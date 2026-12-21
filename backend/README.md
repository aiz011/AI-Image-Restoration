# Backend
The backend is the `python/` package (image I/O, preprocessing, traditional
DIP, DnCNN/Zero-DCE model management, metrics, pipeline). `app.py` is a thin
Streamlit frontend over it, so every feature is also usable from scripts,
notebooks and tests without the UI.
