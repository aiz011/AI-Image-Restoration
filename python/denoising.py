"""Image denoising: traditional filters + DnCNN (AI).

Traditional methods are implemented directly; the AI method delegates to
``model_manager.dncnn_denoise`` which runs real pretrained DnCNN inference
and raises a clear error if weights are missing (never a fake substitute).
"""
from __future__ import annotations

import numpy as np

from . import preprocessing as pre

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None

METHODS = {
    "median": "Median Filter (traditional)",
    "gaussian": "Gaussian Filter (traditional)",
    "bilateral": "Bilateral Filter (traditional)",
    "nlm": "Non-Local Means (traditional)",
    "dncnn": "DnCNN (AI - deep learning)",
}


def median_denoise(array: np.ndarray, kernel_size: int = 5) -> np.ndarray:
    return pre.median_filter(array, kernel_size)


def gaussian_denoise(array: np.ndarray, kernel_size: int = 5, sigma: float = 1.0) -> np.ndarray:
    return pre.gaussian_filter(array, kernel_size, sigma)


def bilateral_denoise(array: np.ndarray, diameter: int = 9,
                      sigma_color: float = 75.0, sigma_space: float = 75.0) -> np.ndarray:
    return pre.bilateral_filter(array, diameter, sigma_color, sigma_space)


def nlm_denoise(array: np.ndarray, strength: float = 10.0) -> np.ndarray:
    """Non-Local Means (Buades et al.). strength = filter parameter h."""
    if cv2 is None:
        raise RuntimeError("Non-Local Means requires OpenCV (pip install opencv-python).")
    if array.ndim == 2:
        return cv2.fastNlMeansDenoising(array, None, h=float(strength),
                                        templateWindowSize=7, searchWindowSize=21)
    return cv2.fastNlMeansDenoisingColored(array, None, float(strength),
                                           float(strength), 7, 21)


def add_gaussian_noise(array: np.ndarray, sigma: float = 25.0, seed: int = 42) -> np.ndarray:
    """Synthetic AWGN for experiments/demos (sigma in grey levels, 0-255)."""
    rng = np.random.default_rng(seed)
    noisy = array.astype(np.float64) + rng.normal(0, sigma, array.shape)
    return np.clip(np.round(noisy), 0, 255).astype(np.uint8)


def add_salt_pepper_noise(array: np.ndarray, amount: float = 0.02, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    noisy = array.copy()
    mask = rng.random(array.shape[:2])
    noisy[mask < amount / 2] = 0
    noisy[mask > 1 - amount / 2] = 255
    return noisy


def denoise(array: np.ndarray, method: str, **params) -> tuple[np.ndarray, dict]:
    """Dispatch. Returns (result, info)."""
    if method == "median":
        return median_denoise(array, params.get("kernel_size", 5)), {"method": METHODS[method]}
    if method == "gaussian":
        return gaussian_denoise(array, params.get("kernel_size", 5),
                                params.get("sigma", 1.0)), {"method": METHODS[method]}
    if method == "bilateral":
        return bilateral_denoise(array, params.get("diameter", 9),
                                 params.get("sigma_color", 75.0),
                                 params.get("sigma_space", 75.0)), {"method": METHODS[method]}
    if method == "nlm":
        return nlm_denoise(array, params.get("strength", 10.0)), {"method": METHODS[method]}
    if method == "dncnn":
        from .model_manager import dncnn_denoise
        result, info = dncnn_denoise(array, strength=params.get("strength", 1.0))
        return result, {"method": METHODS[method], **info}
    raise ValueError(f"Unknown denoising method: {method}. Choose from {list(METHODS)}.")
