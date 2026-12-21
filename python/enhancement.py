"""Low-light enhancement: traditional DIP + Zero-DCE (AI)."""
from __future__ import annotations

import numpy as np

from .image_io import ensure_uint8
from .preprocessing import is_grayscale, to_grayscale

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None

METHODS = {
    "gamma": "Gamma Correction (traditional)",
    "histogram_equalization": "Histogram Equalization (traditional)",
    "clahe": "CLAHE (traditional)",
    "brightness_contrast": "Brightness / Contrast (traditional)",
    "zero_dce": "Zero-DCE (AI - deep learning)",
}


def gamma_correction(array: np.ndarray, gamma: float = 0.5) -> np.ndarray:
    """gamma < 1 brightens shadows; gamma > 1 darkens."""
    if gamma <= 0:
        raise ValueError("Gamma must be positive.")
    lut = np.array([((i / 255.0) ** gamma) * 255 for i in range(256)], dtype=np.uint8)
    return lut[array]


def _equalize_channel(channel: np.ndarray) -> np.ndarray:
    if cv2 is not None:
        return cv2.equalizeHist(channel)
    hist = np.bincount(channel.ravel(), minlength=256).astype(np.float64)
    cdf = np.cumsum(hist)
    cdf_min = cdf[cdf > 0].min() if (cdf > 0).any() else 0
    lut = np.clip((cdf - cdf_min) / max(channel.size - cdf_min, 1) * 255, 0, 255).astype(np.uint8)
    return lut[channel]


def histogram_equalization(array: np.ndarray) -> np.ndarray:
    """Equalizes luminance (Y in YCrCb) so colours are not distorted."""
    if is_grayscale(array):
        return _equalize_channel(array)
    if cv2 is not None:
        ycrcb = cv2.cvtColor(array, cv2.COLOR_RGB2YCrCb)
        ycrcb[..., 0] = cv2.equalizeHist(ycrcb[..., 0])
        return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2RGB)
    return np.stack([_equalize_channel(array[..., i]) for i in range(3)], axis=-1)


def clahe(array: np.ndarray, clip_limit: float = 2.0, tile_grid: int = 8) -> np.ndarray:
    """Contrast Limited Adaptive Histogram Equalization on the L channel (LAB)."""
    if cv2 is None:
        raise RuntimeError("CLAHE requires OpenCV (pip install opencv-python).")
    engine = cv2.createCLAHE(clipLimit=float(clip_limit),
                             tileGridSize=(int(tile_grid), int(tile_grid)))
    if is_grayscale(array):
        return engine.apply(array)
    lab = cv2.cvtColor(array, cv2.COLOR_RGB2LAB)
    lab[..., 0] = engine.apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def brightness_contrast(array: np.ndarray, brightness: float = 30.0,
                        contrast: float = 1.2) -> np.ndarray:
    """output = contrast * input + brightness (clipped)."""
    return ensure_uint8(array.astype(np.float64) * contrast + brightness)


def enhance(array: np.ndarray, method: str, **params) -> tuple[np.ndarray, dict]:
    if method == "gamma":
        return gamma_correction(array, params.get("gamma", 0.5)), {"method": METHODS[method]}
    if method == "histogram_equalization":
        return histogram_equalization(array), {"method": METHODS[method]}
    if method == "clahe":
        return clahe(array, params.get("clip_limit", 2.0),
                     params.get("tile_grid", 8)), {"method": METHODS[method]}
    if method == "brightness_contrast":
        return brightness_contrast(array, params.get("brightness", 30.0),
                                   params.get("contrast", 1.2)), {"method": METHODS[method]}
    if method == "zero_dce":
        from .model_manager import zero_dce_enhance
        result, info = zero_dce_enhance(array)
        return result, {"method": METHODS[method], **info}
    raise ValueError(f"Unknown enhancement method: {method}. Choose from {list(METHODS)}.")
