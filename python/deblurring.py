"""Image deblurring: Wiener deconvolution, unsharp masking, blur simulation.

Honest limitation (also stated in the UI and report): classical deblurring
needs an accurate blur kernel (PSF). With an estimated PSF it can sharpen
mild Gaussian/motion blur, but it cannot recover detail destroyed by severe
or spatially-varying blur the way a trained deep model (e.g. DeblurGAN,
NAFNet) can. No deep deblurring weights are bundled because the available
pretrained models are large and not CPU-friendly for this project; the
extension point is documented in docs/TECHNICAL.md.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import convolve2d

from .image_io import ensure_uint8
from .preprocessing import gaussian_filter, is_grayscale

METHODS = {
    "wiener_gaussian": "Wiener Deconvolution - Gaussian PSF (traditional)",
    "wiener_motion": "Wiener Deconvolution - Motion PSF (traditional)",
    "unsharp": "Unsharp Masking (traditional)",
}


def gaussian_psf(kernel_size: int = 15, sigma: float = 3.0) -> np.ndarray:
    axis = np.arange(kernel_size) - kernel_size // 2
    xx, yy = np.meshgrid(axis, axis)
    psf = np.exp(-(xx ** 2 + yy ** 2) / (2 * sigma ** 2))
    return psf / psf.sum()


def motion_psf(length: int = 15, angle_degrees: float = 0.0) -> np.ndarray:
    """Linear motion blur kernel of given length and angle."""
    size = int(length) if int(length) % 2 == 1 else int(length) + 1
    psf = np.zeros((size, size), dtype=np.float64)
    center = size // 2
    theta = np.deg2rad(angle_degrees)
    for t in np.linspace(-center, center, size * 4):
        x = int(round(center + t * np.cos(theta)))
        y = int(round(center + t * np.sin(theta)))
        if 0 <= x < size and 0 <= y < size:
            psf[y, x] += 1.0
    return psf / psf.sum()


def simulate_blur(array: np.ndarray, blur_type: str = "gaussian", **params) -> np.ndarray:
    """Create a synthetically blurred copy (for experiments with ground truth)."""
    if blur_type == "gaussian":
        return gaussian_filter(array, params.get("kernel_size", 15), params.get("sigma", 3.0))
    if blur_type == "motion":
        psf = motion_psf(params.get("length", 15), params.get("angle", 0.0))
        return _convolve(array, psf)
    raise ValueError(f"Unknown blur type: {blur_type}")


def _convolve(array: np.ndarray, psf: np.ndarray) -> np.ndarray:
    if is_grayscale(array):
        return ensure_uint8(convolve2d(array.astype(np.float64), psf, mode="same", boundary="symm"))
    channels = [convolve2d(array[..., i].astype(np.float64), psf, mode="same", boundary="symm")
                for i in range(3)]
    return ensure_uint8(np.stack(channels, axis=-1))


def _wiener_channel(channel: np.ndarray, psf: np.ndarray, k: float) -> np.ndarray:
    """Wiener filter in the frequency domain:  G = H* / (|H|^2 + K)."""
    h, w = channel.shape
    psf_padded = np.zeros((h, w), dtype=np.float64)
    ph, pw = psf.shape
    psf_padded[:ph, :pw] = psf
    psf_padded = np.roll(psf_padded, shift=(-ph // 2, -pw // 2), axis=(0, 1))
    H = np.fft.fft2(psf_padded)
    G = np.fft.fft2(channel.astype(np.float64))
    wiener = np.conj(H) / (np.abs(H) ** 2 + k)
    restored = np.real(np.fft.ifft2(G * wiener))
    return restored


def wiener_deblur(array: np.ndarray, psf: np.ndarray, k: float = 0.01) -> np.ndarray:
    """k = noise-to-signal power ratio; smaller k = stronger (noisier) deblur.

    The image is reflect-padded before the FFT deconvolution and cropped
    afterwards; without this, the circular FFT boundary creates severe
    ringing at the image edges.
    """
    if k <= 0:
        raise ValueError("Wiener K must be positive.")
    pad = int(max(psf.shape) * 2)
    pad_width = ((pad, pad), (pad, pad)) if is_grayscale(array) else ((pad, pad), (pad, pad), (0, 0))
    padded = np.pad(array, pad_width, mode="reflect")
    if is_grayscale(array):
        restored = _wiener_channel(padded, psf, k)
        return ensure_uint8(restored[pad:-pad, pad:-pad])
    channels = [_wiener_channel(padded[..., i], psf, k)[pad:-pad, pad:-pad] for i in range(3)]
    return ensure_uint8(np.stack(channels, axis=-1))


def unsharp_mask(array: np.ndarray, kernel_size: int = 5, sigma: float = 1.0,
                 amount: float = 1.5) -> np.ndarray:
    blurred = gaussian_filter(array, kernel_size, sigma).astype(np.float64)
    sharpened = array.astype(np.float64) + amount * (array.astype(np.float64) - blurred)
    return ensure_uint8(sharpened)


def deblur(array: np.ndarray, method: str, **params) -> tuple[np.ndarray, dict]:
    if method == "wiener_gaussian":
        psf = gaussian_psf(params.get("kernel_size", 15), params.get("sigma", 3.0))
        return wiener_deblur(array, psf, params.get("k", 0.01)), {"method": METHODS[method]}
    if method == "wiener_motion":
        psf = motion_psf(params.get("length", 15), params.get("angle", 0.0))
        return wiener_deblur(array, psf, params.get("k", 0.01)), {"method": METHODS[method]}
    if method == "unsharp":
        return unsharp_mask(array, params.get("kernel_size", 5), params.get("sigma", 1.0),
                            params.get("amount", 1.5)), {"method": METHODS[method]}
    raise ValueError(f"Unknown deblurring method: {method}. Choose from {list(METHODS)}.")
