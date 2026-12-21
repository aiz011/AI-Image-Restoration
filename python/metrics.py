"""Reference-based image quality metrics: MSE, PSNR, SSIM (+ optional LPIPS).

PSNR/SSIM are only meaningful against a clean reference (ground truth) of the
*same scene*. This module refuses mismatched shapes instead of inventing a
number, and the UI only calls it when the user supplies a reference.
"""
from __future__ import annotations

import math
import time
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np

from .preprocessing import to_grayscale


class MetricError(ValueError):
    pass


def _validate_pair(reference: np.ndarray, restored: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if reference.shape != restored.shape:
        raise MetricError(
            f"Reference {reference.shape} and restored {restored.shape} have different "
            "shapes. PSNR/SSIM need a same-size clean reference of the same scene."
        )
    return reference.astype(np.float64), restored.astype(np.float64)


def mse(reference: np.ndarray, restored: np.ndarray) -> float:
    ref, res = _validate_pair(reference, restored)
    return float(np.mean((ref - res) ** 2))


def psnr(reference: np.ndarray, restored: np.ndarray, data_range: float = 255.0) -> float:
    """Peak Signal-to-Noise Ratio in dB. Identical images -> inf."""
    value = mse(reference, restored)
    if value == 0:
        return math.inf
    return float(10.0 * math.log10((data_range ** 2) / value))


def _ssim_channel(x: np.ndarray, y: np.ndarray, data_range: float = 255.0) -> float:
    """SSIM with an 11x11 Gaussian window (sigma 1.5), Wang et al. 2004."""
    from scipy.ndimage import gaussian_filter
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    mu_x = gaussian_filter(x, 1.5)
    mu_y = gaussian_filter(y, 1.5)
    mu_x2, mu_y2, mu_xy = mu_x ** 2, mu_y ** 2, mu_x * mu_y
    sigma_x2 = gaussian_filter(x ** 2, 1.5) - mu_x2
    sigma_y2 = gaussian_filter(y ** 2, 1.5) - mu_y2
    sigma_xy = gaussian_filter(x * y, 1.5) - mu_xy
    numerator = (2 * mu_xy + c1) * (2 * sigma_xy + c2)
    denominator = (mu_x2 + mu_y2 + c1) * (sigma_x2 + sigma_y2 + c2)
    return float(np.mean(numerator / denominator))


def ssim(reference: np.ndarray, restored: np.ndarray, data_range: float = 255.0) -> float:
    _validate_pair(reference, restored)
    try:
        from skimage.metrics import structural_similarity
        channel_axis = -1 if reference.ndim == 3 else None
        return float(structural_similarity(reference, restored,
                                           data_range=data_range, channel_axis=channel_axis))
    except ImportError:
        if reference.ndim == 2:
            return _ssim_channel(reference.astype(np.float64), restored.astype(np.float64), data_range)
        return float(np.mean([
            _ssim_channel(reference[..., i].astype(np.float64),
                          restored[..., i].astype(np.float64), data_range)
            for i in range(reference.shape[2])
        ]))


def lpips_score(reference: np.ndarray, restored: np.ndarray) -> float:
    """Optional perceptual metric. Requires `pip install lpips` (downloads VGG weights)."""
    try:
        import lpips
        import torch
    except ImportError as exc:
        raise MetricError(
            "LPIPS is optional and not installed. Run: pip install lpips"
        ) from exc
    _validate_pair(reference, restored)

    def to_tensor(img: np.ndarray):
        rgb = img if img.ndim == 3 else np.stack([img] * 3, axis=-1)
        tensor = torch.from_numpy(rgb.astype(np.float32) / 127.5 - 1.0)
        return tensor.permute(2, 0, 1).unsqueeze(0)

    model = lpips.LPIPS(net="vgg", verbose=False)
    with torch.no_grad():
        return float(model(to_tensor(reference), to_tensor(restored)).item())


@dataclass
class QualityReport:
    mse: float
    psnr_db: float
    ssim: float
    lpips: float | None = None

    def as_rows(self) -> list[dict[str, str]]:
        rows = [
            {"Metric": "MSE (lower is better)", "Value": f"{self.mse:.4f}"},
            {"Metric": "PSNR dB (higher is better)",
             "Value": "inf (identical)" if math.isinf(self.psnr_db) else f"{self.psnr_db:.2f}"},
            {"Metric": "SSIM (1.0 = identical)", "Value": f"{self.ssim:.4f}"},
        ]
        if self.lpips is not None:
            rows.append({"Metric": "LPIPS (lower is better)", "Value": f"{self.lpips:.4f}"})
        return rows


def evaluate(reference: np.ndarray, restored: np.ndarray,
             include_lpips: bool = False) -> QualityReport:
    report = QualityReport(mse=mse(reference, restored),
                           psnr_db=psnr(reference, restored),
                           ssim=ssim(reference, restored))
    if include_lpips:
        report.lpips = lpips_score(reference, restored)
    return report


@contextmanager
def timed():
    """Context manager yielding a dict that receives elapsed seconds."""
    result: dict[str, float] = {}
    start = time.perf_counter()
    try:
        yield result
    finally:
        result["seconds"] = time.perf_counter() - start
