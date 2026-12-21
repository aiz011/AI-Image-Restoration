"""Traditional DIP preprocessing: resize, colour conversion, filters, analysis."""
from __future__ import annotations

import numpy as np
from PIL import Image

try:
    import cv2
except ImportError:  # pragma: no cover - exercised only without OpenCV
    cv2 = None

from .image_io import ensure_uint8


def is_grayscale(array: np.ndarray) -> bool:
    return array.ndim == 2


def to_grayscale(array: np.ndarray) -> np.ndarray:
    """RGB -> grayscale using ITU-R BT.601 luminance weights."""
    if is_grayscale(array):
        return array.copy()
    rgb = array.astype(np.float64)
    gray = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    return ensure_uint8(gray)


def to_rgb(array: np.ndarray) -> np.ndarray:
    if not is_grayscale(array):
        return array.copy()
    return np.stack([array] * 3, axis=-1)


def resize_image(array: np.ndarray, width: int, height: int) -> np.ndarray:
    if width < 1 or height < 1:
        raise ValueError("Width and height must be positive.")
    return np.asarray(Image.fromarray(ensure_uint8(array)).resize((width, height), Image.LANCZOS))


def resize_max_side(array: np.ndarray, max_side: int) -> tuple[np.ndarray, bool]:
    """Downscale so the longest side is <= max_side. Returns (image, was_resized)."""
    h, w = array.shape[:2]
    longest = max(h, w)
    if longest <= max_side:
        return array, False
    scale = max_side / longest
    return resize_image(array, max(1, round(w * scale)), max(1, round(h * scale))), True


def normalize(array: np.ndarray) -> np.ndarray:
    """uint8 [0,255] -> float32 [0,1] (the input range of DnCNN / Zero-DCE)."""
    return array.astype(np.float32) / 255.0


def denormalize(array: np.ndarray) -> np.ndarray:
    return ensure_uint8(np.clip(array, 0.0, 1.0) * 255.0)


def _odd_kernel(kernel_size: int) -> int:
    kernel_size = int(kernel_size)
    if kernel_size < 1:
        raise ValueError("Kernel size must be at least 1.")
    return kernel_size if kernel_size % 2 == 1 else kernel_size + 1


def gaussian_filter(array: np.ndarray, kernel_size: int = 5, sigma: float = 1.0) -> np.ndarray:
    k = _odd_kernel(kernel_size)
    if cv2 is not None:
        return cv2.GaussianBlur(array, (k, k), sigmaX=sigma)
    from scipy.ndimage import gaussian_filter as _gf
    sigma_axes = sigma if is_grayscale(array) else (sigma, sigma, 0)
    return ensure_uint8(_gf(array.astype(np.float64), sigma_axes))


def median_filter(array: np.ndarray, kernel_size: int = 5) -> np.ndarray:
    k = _odd_kernel(kernel_size)
    if cv2 is not None and k <= 5:
        return cv2.medianBlur(array, k)
    from scipy.ndimage import median_filter as _mf
    size = (k, k) if is_grayscale(array) else (k, k, 1)
    return _mf(array, size=size)


def bilateral_filter(array: np.ndarray, diameter: int = 9,
                     sigma_color: float = 75.0, sigma_space: float = 75.0) -> np.ndarray:
    if cv2 is None:
        raise RuntimeError("Bilateral filtering requires OpenCV (pip install opencv-python).")
    return cv2.bilateralFilter(array, int(diameter), float(sigma_color), float(sigma_space))


def histogram(array: np.ndarray) -> dict[str, np.ndarray]:
    """Per-channel 256-bin histograms. Keys: 'gray' or 'R','G','B'."""
    if is_grayscale(array):
        return {"gray": np.bincount(array.ravel(), minlength=256)}
    return {name: np.bincount(array[..., i].ravel(), minlength=256)
            for i, name in enumerate(("R", "G", "B"))}


def estimate_noise_sigma(array: np.ndarray) -> float:
    """Immerkaer (1996) robust noise-level estimate from the Laplacian response.

    Returns sigma in grey levels (0-255 scale). Useful to choose a DnCNN
    noise level / filter strength instead of guessing.
    """
    gray = to_grayscale(array).astype(np.float64)
    kernel = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float64)
    from scipy.signal import convolve2d
    response = np.abs(convolve2d(gray, kernel, mode="valid"))
    h, w = gray.shape
    sigma = np.sqrt(np.pi / 2.0) / (6.0 * (w - 2) * (h - 2)) * response.sum()
    return float(sigma)


def brightness_stats(array: np.ndarray) -> dict[str, float]:
    gray = to_grayscale(array).astype(np.float64)
    mean = float(gray.mean())
    return {
        "mean_brightness": mean,                      # 0-255
        "mean_brightness_normalized": mean / 255.0,   # 0-1
        "std_deviation": float(gray.std()),
        "min_intensity": float(gray.min()),
        "max_intensity": float(gray.max()),
        "dark_pixel_ratio": float((gray < 50).mean()),
        "bright_pixel_ratio": float((gray > 200).mean()),
        "is_low_light": bool(mean < 90),
    }


def sharpness(array: np.ndarray) -> float:
    """Variance of the Laplacian - higher means sharper / more detail."""
    gray = to_grayscale(array).astype(np.float64)
    if cv2 is not None:
        return float(cv2.Laplacian(gray, cv2.CV_64F).var())
    from scipy.ndimage import laplace
    return float(laplace(gray).var())
