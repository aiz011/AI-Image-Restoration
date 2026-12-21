"""Flask deployment tests (test client, no live server needed)."""
import io
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from flask_app import app
from python.image_io import image_to_png_bytes


@pytest.fixture
def client():
    app.config["TESTING"] = True
    return app.test_client()


@pytest.fixture
def png_bytes():
    img = np.zeros((64, 96, 3), dtype=np.uint8)
    img[..., 0] = np.linspace(0, 255, 96, dtype=np.uint8)[None, :]
    img[..., 1] = 120
    img[10:40, 20:60] = (220, 80, 60)
    return image_to_png_bytes(img)


def test_index_and_health(client):
    assert client.get("/").status_code == 200
    health = client.get("/health").get_json()
    assert health["status"] == "ok" and len(health["models"]) == 3


def test_methods_endpoint(client):
    methods = client.get("/api/methods").get_json()
    assert "dncnn" in methods["denoising"]
    assert "zero_dce" in methods["enhancement"]


def test_restore_traditional(client, png_bytes):
    res = client.post("/api/restore", data={
        "image": (io.BytesIO(png_bytes), "test.png"),
        "task": "denoising", "method": "median", "kernel_size": "5",
    }, content_type="multipart/form-data")
    assert res.status_code == 200
    data = res.get_json()
    assert data["method_label"].startswith("Median")
    assert data["restored_png_base64"]
    assert data["quality_vs_reference"] is None  # no reference -> no fake metrics


def test_restore_with_reference_metrics(client, png_bytes):
    res = client.post("/api/restore", data={
        "image": (io.BytesIO(png_bytes), "test.png"),
        "reference": (io.BytesIO(png_bytes), "clean.png"),
        "task": "enhancement", "method": "gamma", "gamma": "0.8",
    }, content_type="multipart/form-data")
    assert res.status_code == 200
    quality = res.get_json()["quality_vs_reference"]
    assert quality is not None and quality["ssim"] <= 1.0


def test_restore_rejects_bad_upload(client):
    res = client.post("/api/restore", data={
        "image": (io.BytesIO(b"not an image"), "bad.png"),
        "task": "denoising", "method": "median",
    }, content_type="multipart/form-data")
    assert res.status_code == 400
    assert "error" in res.get_json()


def test_analyze_endpoint(client, png_bytes):
    res = client.post("/api/analyze", data={
        "image": (io.BytesIO(png_bytes), "test.png"),
    }, content_type="multipart/form-data")
    assert res.status_code == 200
    assert "estimated_noise_sigma" in res.get_json()
