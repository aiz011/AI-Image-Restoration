"""Test suite. Run:  python -m pytest tests/ -v
AI architecture tests use randomly-initialised networks ONLY to verify
shapes/weight-compatibility structure - they are not quality tests and are
never presented as AI results. Real AI inference is tested only when the
official pretrained weights are present on disk.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from python import deblurring, denoising, enhancement, model_manager, pipeline, preprocessing as pre
from python.image_io import (ImageValidationError, image_to_png_bytes, load_image_bytes,
                             save_image)
from python.metrics import MetricError, evaluate, mse, psnr, ssim

rng = np.random.default_rng(0)


@pytest.fixture
def colour_image():
    base = np.zeros((96, 128, 3), dtype=np.uint8)
    base[..., 0] = np.linspace(0, 255, 128, dtype=np.uint8)[None, :]
    base[..., 1] = np.linspace(0, 255, 96, dtype=np.uint8)[:, None]
    base[..., 2] = 128
    base[20:50, 30:70] = (230, 80, 60)
    return base


@pytest.fixture
def gray_image(colour_image):
    return pre.to_grayscale(colour_image)


# --------------------------------------------------------------- image I/O
def test_load_valid_png(colour_image):
    loaded = load_image_bytes(image_to_png_bytes(colour_image), "test.png")
    assert loaded.array.shape == colour_image.shape
    assert not loaded.is_grayscale


def test_load_grayscale_png(gray_image):
    loaded = load_image_bytes(image_to_png_bytes(gray_image), "gray.png")
    assert loaded.is_grayscale


def test_invalid_format_rejected():
    with pytest.raises(ImageValidationError):
        load_image_bytes(b"not an image", "file.gif")


def test_corrupted_image_rejected():
    with pytest.raises(ImageValidationError):
        load_image_bytes(b"\x89PNG garbage bytes", "broken.png")


def test_empty_upload_rejected():
    with pytest.raises(ImageValidationError):
        load_image_bytes(b"", "empty.png")


def test_save_and_reload(tmp_path, colour_image):
    path = save_image(colour_image, tmp_path / "out.png")
    assert path.exists() and path.stat().st_size > 0


# ------------------------------------------------------------ preprocessing
def test_grayscale_and_rgb_roundtrip(colour_image):
    gray = pre.to_grayscale(colour_image)
    assert gray.ndim == 2
    assert pre.to_rgb(gray).shape == colour_image.shape


def test_resize_and_normalize(colour_image):
    small, changed = pre.resize_max_side(colour_image, 64)
    assert changed and max(small.shape[:2]) == 64
    normalised = pre.normalize(colour_image)
    assert normalised.dtype == np.float32 and normalised.max() <= 1.0
    assert np.allclose(pre.denormalize(normalised), colour_image, atol=1)


def test_filters_preserve_shape(colour_image, gray_image):
    for img in (colour_image, gray_image):
        assert pre.gaussian_filter(img, 5, 1.0).shape == img.shape
        assert pre.median_filter(img, 5).shape == img.shape
        assert pre.bilateral_filter(img).shape == img.shape


def test_histogram_and_noise_estimate(colour_image):
    hist = pre.histogram(colour_image)
    assert set(hist) == {"R", "G", "B"} and hist["R"].sum() == 96 * 128
    clean_sigma = pre.estimate_noise_sigma(colour_image)
    noisy_sigma = pre.estimate_noise_sigma(denoising.add_gaussian_noise(colour_image, 25))
    assert noisy_sigma > clean_sigma
    assert 15 < noisy_sigma < 40  # estimator is approximate; sigma was 25


# --------------------------------------------------------------- denoising
def test_traditional_denoising_improves_psnr(colour_image):
    noisy = denoising.add_gaussian_noise(colour_image, sigma=25)
    for method in ("median", "gaussian", "bilateral", "nlm"):
        result, _ = denoising.denoise(noisy, method)
        assert result.shape == colour_image.shape and result.dtype == np.uint8
        assert psnr(colour_image, result) > psnr(colour_image, noisy), method


def test_median_beats_gaussian_on_salt_pepper(colour_image):
    noisy = denoising.add_salt_pepper_noise(colour_image, amount=0.05)
    median, _ = denoising.denoise(noisy, "median", kernel_size=5)
    gaussian, _ = denoising.denoise(noisy, "gaussian", kernel_size=5)
    assert psnr(colour_image, median) > psnr(colour_image, gaussian)


# ------------------------------------------------------------- enhancement
def test_enhancement_brightens_dark_image(colour_image):
    dark = (colour_image.astype(np.float64) * 0.25).astype(np.uint8)
    for method in ("gamma", "histogram_equalization", "clahe", "brightness_contrast"):
        result, _ = enhancement.enhance(dark, method)
        assert result.shape == dark.shape
        assert result.mean() > dark.mean(), method


def test_gamma_validation(colour_image):
    with pytest.raises(ValueError):
        enhancement.gamma_correction(colour_image, gamma=0)


# -------------------------------------------------------------- deblurring
def test_wiener_deblur_improves_psnr(colour_image):
    blurred = deblurring.simulate_blur(colour_image, "gaussian", kernel_size=15, sigma=3.0)
    result, _ = deblurring.deblur(blurred, "wiener_gaussian", kernel_size=15, sigma=3.0, k=0.001)
    assert psnr(colour_image, result) > psnr(colour_image, blurred)
    assert pre.sharpness(result) > pre.sharpness(blurred)


def test_motion_blur_and_unsharp(colour_image):
    blurred = deblurring.simulate_blur(colour_image, "motion", length=15, angle=0)
    result, _ = deblurring.deblur(blurred, "wiener_motion", length=15, angle=0, k=0.001)
    assert result.shape == colour_image.shape
    sharpened, _ = deblurring.deblur(blurred, "unsharp", amount=1.5)
    assert pre.sharpness(sharpened) > pre.sharpness(blurred)


# ----------------------------------------------------------------- metrics
def test_metrics_identical_images(colour_image):
    assert mse(colour_image, colour_image) == 0
    assert psnr(colour_image, colour_image) == float("inf")
    assert ssim(colour_image, colour_image) == pytest.approx(1.0, abs=1e-6)


def test_metrics_known_mse():
    a = np.zeros((10, 10), dtype=np.uint8)
    b = np.full((10, 10), 10, dtype=np.uint8)
    assert mse(a, b) == 100.0
    assert psnr(a, b) == pytest.approx(28.13, abs=0.01)


def test_metrics_reject_mismatched_shapes():
    with pytest.raises(MetricError):
        evaluate(np.zeros((10, 10), np.uint8), np.zeros((12, 10), np.uint8))


# ---------------------------------------------------------------- pipeline
def test_pipeline_traditional_with_reference(colour_image):
    noisy = denoising.add_gaussian_noise(colour_image, 25)
    result = pipeline.run_restoration(noisy, "denoising", "median", reference=colour_image)
    assert result.quality is not None and result.processing_time_seconds >= 0
    assert result.summary()["quality_vs_reference"]["psnr_db"] > 0


def test_pipeline_without_reference_has_no_fake_metrics(colour_image):
    result = pipeline.run_restoration(colour_image, "enhancement", "gamma", gamma=0.6)
    assert result.quality is None


def test_pipeline_rejects_unknown_method(colour_image):
    with pytest.raises(ValueError):
        pipeline.run_restoration(colour_image, "denoising", "magic")


# ---------------------------------------------------------------- AI models
def test_ai_missing_weights_raise_clear_error(colour_image, monkeypatch):
    """AI must never silently fall back to a traditional filter."""
    spec = model_manager.MODEL_REGISTRY["dncnn_color"]
    if spec.path.exists():
        pytest.skip("Weights present - covered by real inference test")
    with pytest.raises(model_manager.ModelWeightsMissing):
        denoising.denoise(colour_image, "dncnn")


def test_dncnn_architecture_shapes():
    torch = pytest.importorskip("torch")
    module = model_manager._load_module_from_file(
        "dncnn_model", ROOT / "models" / "dncnn" / "dncnn_model.py")
    colour = module.DnCNN(in_channels=3, num_channels=64, num_layers=20)
    gray = module.DnCNN(in_channels=1, num_channels=64, num_layers=17)
    with torch.no_grad():
        assert colour(torch.rand(1, 3, 32, 40)).shape == (1, 3, 32, 40)
        assert gray(torch.rand(1, 1, 32, 40)).shape == (1, 1, 32, 40)
    # State-dict keys must match the official KAIR release naming.
    keys = list(colour.state_dict())
    assert keys[0] == "model.0.weight" and keys[-1] == "model.38.bias"


def test_zero_dce_architecture_shapes():
    torch = pytest.importorskip("torch")
    module = model_manager._load_module_from_file(
        "zero_dce_model", ROOT / "models" / "zero_dce" / "zero_dce_model.py")
    net = module.DCENet(num_features=32)
    with torch.no_grad():
        intermediate, enhanced, params = net(torch.rand(1, 3, 32, 40))
    assert enhanced.shape == (1, 3, 32, 40)
    assert params.shape == (1, 24, 32, 40)
    assert set(net.state_dict()) >= {"e_conv1.weight", "e_conv7.bias"}


@pytest.mark.parametrize("key", ["dncnn_color", "zero_dce"])
def test_real_pretrained_inference_if_weights_present(key, colour_image):
    """Runs only when official weights were downloaded; verifies real AI output."""
    if not model_manager.MODEL_REGISTRY[key].path.exists():
        pytest.skip(f"{key} weights not downloaded (python download_weights.py)")
    if key == "dncnn_color":
        noisy = denoising.add_gaussian_noise(colour_image, sigma=25)
        result, info = denoising.denoise(noisy, "dncnn")
        assert psnr(colour_image, result) > psnr(colour_image, noisy)
    else:
        dark = (colour_image.astype(np.float64) * 0.3).astype(np.uint8)
        result, info = enhancement.enhance(dark, "zero_dce")
        assert result.mean() > dark.mean()
    assert result.shape == colour_image.shape and result.dtype == np.uint8
