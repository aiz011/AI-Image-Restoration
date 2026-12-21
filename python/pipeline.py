"""Restoration pipeline: one entry point used by the UI, scripts and tests."""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

from . import deblurring, denoising, enhancement
from .image_io import save_image
from .metrics import QualityReport, evaluate
from .preprocessing import brightness_stats, estimate_noise_sigma, sharpness

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIRS = {
    "denoising": PROJECT_ROOT / "outputs" / "denoised",
    "enhancement": PROJECT_ROOT / "outputs" / "enhanced",
    "deblurring": PROJECT_ROOT / "outputs" / "deblurred",
}
TASK_METHODS = {
    "denoising": denoising.METHODS,
    "enhancement": enhancement.METHODS,
    "deblurring": deblurring.METHODS,
}
_DISPATCH = {
    "denoising": denoising.denoise,
    "enhancement": enhancement.enhance,
    "deblurring": deblurring.deblur,
}


@dataclass
class RestorationResult:
    task: str
    method: str
    method_label: str
    image: np.ndarray = field(repr=False)
    processing_time_seconds: float = 0.0
    info: dict = field(default_factory=dict)
    quality: QualityReport | None = None     # only when a reference was supplied
    input_stats: dict = field(default_factory=dict)
    output_stats: dict = field(default_factory=dict)
    timestamp: str = ""

    def summary(self) -> dict:
        data = {
            "task": self.task,
            "method": self.method,
            "method_label": self.method_label,
            "processing_time_seconds": round(self.processing_time_seconds, 4),
            "timestamp": self.timestamp,
            "info": self.info,
        }
        if self.quality is not None:
            data["quality_vs_reference"] = {
                "mse": round(self.quality.mse, 4),
                "psnr_db": round(self.quality.psnr_db, 2),
                "ssim": round(self.quality.ssim, 4),
            }
        return data


def image_stats(array: np.ndarray) -> dict:
    stats = brightness_stats(array)
    stats["sharpness_laplacian_variance"] = round(sharpness(array), 2)
    stats["estimated_noise_sigma"] = round(estimate_noise_sigma(array), 2)
    return stats


def run_restoration(array: np.ndarray, task: str, method: str,
                    reference: np.ndarray | None = None,
                    include_lpips: bool = False, **params) -> RestorationResult:
    """Run one restoration method. Raises ValueError for unknown task/method,
    ModelWeightsMissing for AI methods without downloaded weights."""
    if task not in _DISPATCH:
        raise ValueError(f"Unknown task '{task}'. Choose from {list(_DISPATCH)}.")
    if method not in TASK_METHODS[task]:
        raise ValueError(f"Unknown method '{method}' for {task}. "
                         f"Choose from {list(TASK_METHODS[task])}.")
    start = time.perf_counter()
    result_image, info = _DISPATCH[task](array, method, **params)
    elapsed = time.perf_counter() - start

    quality = None
    if reference is not None:
        # evaluate() raises on shape mismatch - metrics are never faked.
        quality = evaluate(reference, result_image, include_lpips=include_lpips)

    return RestorationResult(
        task=task, method=method, method_label=TASK_METHODS[task][method],
        image=result_image, processing_time_seconds=elapsed, info=info,
        quality=quality, input_stats=image_stats(array),
        output_stats=image_stats(result_image),
        timestamp=datetime.now().isoformat(timespec="seconds"),
    )


def save_result(result: RestorationResult, source_name: str = "image") -> Path:
    """Save restored image + append to outputs/history.json (activity log)."""
    stem = Path(source_name).stem or "image"
    filename = f"{stem}_{result.task}_{result.method}.png"
    path = save_image(result.image, OUTPUT_DIRS[result.task] / filename)
    history_path = PROJECT_ROOT / "outputs" / "history.json"
    history = []
    if history_path.exists():
        try:
            history = json.loads(history_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            history = []
    entry = result.summary()
    entry["output_file"] = str(path.relative_to(PROJECT_ROOT))
    entry["source_file"] = source_name
    history.append(entry)
    history_path.parent.mkdir(parents=True, exist_ok=True)
    history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    return path


def load_history() -> list[dict]:
    history_path = PROJECT_ROOT / "outputs" / "history.json"
    if not history_path.exists():
        return []
    try:
        return json.loads(history_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return []
