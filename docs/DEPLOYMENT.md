# Deployment (Streamlit Community Cloud - free)
The app is deployment-ready: `.streamlit/config.toml` is included,
`requirements.txt` installs CPU-only PyTorch, and official DnCNN/Zero-DCE
weights auto-download from the authors' releases on first AI use
(set `AUTO_DOWNLOAD_MODELS=0` to disable).

## Steps
1. Create a **public** GitHub repository named `AI-Image-Restoration`
   (do not initialise with a README).
2. Push this project to it (code + docs only; `.gitignore` already excludes
   weights, sample images and outputs - the server fetches weights itself).
3. Go to https://share.streamlit.io -> Sign in with GitHub -> **Create app**
   -> repository `aiz011/AI-Image-Restoration`, branch `main`,
   main file path `app.py` -> **Deploy**.
4. First build takes a few minutes (PyTorch CPU install). The app URL will be
   like `https://ai-image-restoration.streamlit.app` (exact subdomain is
   chosen/assigned during setup).

## Notes for the free tier
- ~1 GB RAM: DnCNN on large images is tiled, but advise users to keep
  images <= 1024 px (the app has a resize control) for speed.
- The app sleeps after inactivity and wakes on first visit (~30 s).
- Uploaded images are processed in memory; saved outputs/history live on
  the ephemeral server disk and reset on redeploy/restart.
- Zero-DCE weights are CC BY-NC 4.0: keep the deployment non-commercial
  and keep attribution (About page + docs/MODEL_LICENSES.md).

# Flask deployment (Render / Railway / Docker / VPS)
`flask_app.py` serves the same backend (traditional DIP + DnCNN/Zero-DCE)
as a Flask web UI + JSON API (`/health`, `/api/methods`, `/api/status`,
`/api/analyze`, `POST /api/restore`).

## Render (free, blueprint included)
1. Push this project to a public GitHub repo (see above).
2. https://render.com -> New -> Blueprint -> select the repo.
   `render.yaml` configures build (`pip install -r requirements.txt`),
   start (`gunicorn -w 1 --threads 4 --timeout 300 -b 0.0.0.0:$PORT flask_app:app`)
   and the `/health` check automatically.
3. Deploy. First build installs CPU PyTorch (several minutes); official
   model weights auto-download on first AI request.

## Railway / Heroku-style
`Procfile` is included: `web: gunicorn -w 1 --threads 4 --timeout 300 -b 0.0.0.0:$PORT flask_app:app`

## Docker (any VPS / Fly.io / Cloud Run)
```bash
docker build -t ai-image-restoration .
docker run -p 5000:5000 ai-image-restoration
# -> http://localhost:5000
```
Weights are downloaded at image build time so the first request is fast.

## Local
```bash
pip install -r requirements.txt
python flask_app.py        # http://localhost:5000
```
Keep gunicorn at 1 worker (models cached in-process); use threads for
concurrency. Free tiers have ~512 MB-1 GB RAM: images are downscaled to
1600 px max in the Flask API to bound memory/time.
