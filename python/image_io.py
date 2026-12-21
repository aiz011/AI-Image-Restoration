"""Image loading / saving / validation.

All images inside the project are NumPy ``uint8`` arrays:
  * grayscale -> shape (H, W)
  * colour    -> shape (H, W, 3) in RGB order
The original uploaded file is never modified.
"""
from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError

SUPPORTED_FORMATS = {".jpg", ".jpeg", ".png", ".bmp"}
MAX_PIXELS = 40_000_000  # safety guard against decompression bombs / OOM


class ImageValidationError(ValueError):
    """Raised for invalid, corrupted or unsupported images."""


@dataclass
class LoadedImage:
    array: np.ndarray          # uint8, (H, W) or (H, W, 3) RGB
    filename: str
    file_size_bytes: int
    original_mode: str

    @property
    def width(self) -> int:
        return int(self.array.shape[1])

    @property
    def height(self) -> int:
        return int(self.array.shape[0])

    @property
    def is_grayscale(self) -> bool:
        return self.array.ndim == 2

    @property
    def dimensions(self) -> str:
        ch = 1 if self.is_grayscale else 3
        return f"{self.width} x {self.height} px, {ch} channel(s)"


def validate_filename(filename: str) -> None:
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_FORMATS:
        raise ImageValidationError(
            f"Unsupported format '{suffix or filename}'. "
            f"Please upload one of: {', '.join(sorted(SUPPORTED_FORMATS))}."
        )


def load_image_bytes(data: bytes, filename: str) -> LoadedImage:
    """Load and validate an image from raw bytes (e.g. a Streamlit upload)."""
    if not data:
        raise ImageValidationError("The uploaded file is empty.")
    validate_filename(filename)
    try:
        with Image.open(io.BytesIO(data)) as img:
            img.load()
            mode = img.mode
            if img.width * img.height > MAX_PIXELS:
                raise ImageValidationError(
                    f"Image is too large ({img.width}x{img.height}). "
                    f"Maximum supported size is {MAX_PIXELS // 1_000_000} megapixels."
                )
            if mode in ("L", "I;16", "I"):
                array = np.asarray(img.convert("L"), dtype=np.uint8).copy()
            else:
                # RGB, RGBA, P, CMYK ... -> RGB (alpha is composited on white)
                if mode in ("RGBA", "LA", "PA") or (mode == "P" and "transparency" in img.info):
                    rgba = img.convert("RGBA")
                    background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
                    array = np.asarray(Image.alpha_composite(background, rgba).convert("RGB"),
                                       dtype=np.uint8).copy()
                else:
                    array = np.asarray(img.convert("RGB"), dtype=np.uint8).copy()
    except ImageValidationError:
        raise
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ImageValidationError(
            f"Could not read '{filename}'. The file may be corrupted or not a real image."
        ) from exc
    if array.size == 0 or min(array.shape[:2]) < 2:
        raise ImageValidationError("Image dimensions are too small to process.")
    return LoadedImage(array=array, filename=filename,
                       file_size_bytes=len(data), original_mode=mode)


def load_image_file(path: str | Path) -> LoadedImage:
    path = Path(path)
    if not path.exists():
        raise ImageValidationError(f"File not found: {path}")
    return load_image_bytes(path.read_bytes(), path.name)


def ensure_uint8(array: np.ndarray) -> np.ndarray:
    """Convert a float [0,1] or [0,255] array to clipped uint8."""
    arr = np.asarray(array)
    if arr.dtype == np.uint8:
        return arr
    arr = arr.astype(np.float64)
    if arr.size and arr.max() <= 1.0 + 1e-6:
        arr = arr * 255.0
    return np.clip(np.round(arr), 0, 255).astype(np.uint8)


def to_pil(array: np.ndarray) -> Image.Image:
    return Image.fromarray(ensure_uint8(array))


def image_to_png_bytes(array: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    to_pil(array).save(buffer, format="PNG")
    return buffer.getvalue()


def save_image(array: np.ndarray, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    to_pil(array).save(path)
    return path


def format_file_size(num_bytes: int) -> str:
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} GB"
