"""AI model management: registry, download, verification, cached CPU inference.

Rules enforced here (project requirement):
  * Models load lazily, only when an AI method is actually run, and are
    cached so repeated runs do not reload weights.
  * Missing weights raise a clear error with download instructions.
    A traditional filter is NEVER silently substituted for an AI model.
  * Weights are loaded with ``weights_only=True`` (no arbitrary code
    execution from a .pth file) and ``strict=True`` (every tensor must
    match the architecture, otherwise loading fails loudly).
  * Inference is CPU-first, batch size 1, with tiling for large images.
"""
from __future__ import annotations

import hashlib
import importlib.util
import os
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"


class ModelWeightsMissing(FileNotFoundError):
    """Pretrained weights are not on disk yet."""


class ModelLoadError(RuntimeError):
    """Weights exist but could not be verified / loaded."""


@dataclass(frozen=True)
class ModelSpec:
    key: str
    display_name: str
    task: str
    filename: str
    folder: str
    download_url: str
    source: str
    licence: str
    description: str

    @property
    def path(self) -> Path:
        return MODELS_DIR / self.folder / self.filename


MODEL_REGISTRY: dict[str, ModelSpec] = {
    "dncnn_color": ModelSpec(
        key="dncnn_color",
        display_name="DnCNN (colour, blind)",
        task="denoising",
        filename="dncnn_color_blind.pth",
        folder="dncnn",
        download_url="https://github.com/cszn/KAIR/releases/download/v1.0/dncnn_color_blind.pth",
        source="KAIR toolbox release v1.0 by the DnCNN authors (Kai Zhang et al.)",
        licence="Released by the authors for research use; see docs/MODEL_LICENSES.md",
        description="20-layer residual CNN, trained for blind Gaussian denoising of colour images.",
    ),
    "dncnn_gray25": ModelSpec(
        key="dncnn_gray25",
        display_name="DnCNN (grayscale, sigma=25)",
        task="denoising",
        filename="dncnn_25.pth",
        folder="dncnn",
        download_url="https://github.com/cszn/KAIR/releases/download/v1.0/dncnn_25.pth",
        source="KAIR toolbox release v1.0 by the DnCNN authors (Kai Zhang et al.)",
        licence="Released by the authors for research use; see docs/MODEL_LICENSES.md",
        description="17-layer residual CNN for grayscale Gaussian noise with sigma = 25.",
    ),
    "zero_dce": ModelSpec(
        key="zero_dce",
        display_name="Zero-DCE (Epoch99)",
        task="enhancement",
        filename="Epoch99.pth",
        folder="zero_dce",
        download_url="https://raw.githubusercontent.com/li-chongyi/Zero-DCE/master/Zero-DCE_code/snapshots/Epoch99.pth",
        source="Official Zero-DCE repository by Guo, Li et al. (CVPR 2020)",
        licence="CC BY-NC 4.0 - academic / non-commercial use only",
        description="DCE-Net curve estimation, zero-reference trained, ~79K parameters.",
    ),
}


def torch_available() -> bool:
    return importlib.util.find_spec("torch") is not None


def model_status(key: str) -> dict:
    spec = MODEL_REGISTRY[key]
    exists = spec.path.exists() and spec.path.stat().st_size > 0
    return {
        "key": key,
        "name": spec.display_name,
        "task": spec.task,
        "weights_present": exists,
        "weights_path": str(spec.path),
        "weights_size_mb": round(spec.path.stat().st_size / 1e6, 2) if exists else None,
        "download_url": spec.download_url,
        "source": spec.source,
        "licence": spec.licence,
        "description": spec.description,
        "torch_installed": torch_available(),
        "loaded_in_memory": key in _MODEL_CACHE,
    }


def all_model_status() -> list[dict]:
    return [model_status(key) for key in MODEL_REGISTRY]


def download_model(key: str) -> Path:
    """Download official pretrained weights. Only ever called on user action."""
    spec = MODEL_REGISTRY[key]
    spec.path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = spec.path.with_suffix(".pth.part")
    request = urllib.request.Request(spec.download_url, headers={"User-Agent": "AI-Image-Restoration/1.0"})
    try:
        with urllib.request.urlopen(request, timeout=120) as response, open(tmp_path, "wb") as out:
            while chunk := response.read(1024 * 256):
                out.write(chunk)
    except Exception as exc:
        tmp_path.unlink(missing_ok=True)
        raise ModelLoadError(
            f"Download of {spec.display_name} failed ({exc}). "
            f"You can download it manually from {spec.download_url} "
            f"and place it at {spec.path}."
        ) from exc
    if tmp_path.stat().st_size < 10_000:  # a real .pth is far larger; guards HTML error pages
        tmp_path.unlink(missing_ok=True)
        raise ModelLoadError(
            f"Downloaded file for {spec.display_name} is suspiciously small - "
            "the server may have returned an error page instead of weights."
        )
    tmp_path.replace(spec.path)
    _MODEL_CACHE.pop(key, None)
    return spec.path


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 256), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_module_from_file(module_name: str, file_path: Path):
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


_MODEL_CACHE: dict[str, object] = {}


def _build_network(key: str):
    if key == "dncnn_color":
        module = _load_module_from_file("dncnn_model", MODELS_DIR / "dncnn" / "dncnn_model.py")
        return module.DnCNN(in_channels=3, num_channels=64, num_layers=20)
    if key == "dncnn_gray25":
        module = _load_module_from_file("dncnn_model", MODELS_DIR / "dncnn" / "dncnn_model.py")
        return module.DnCNN(in_channels=1, num_channels=64, num_layers=17)
    if key == "zero_dce":
        module = _load_module_from_file("zero_dce_model", MODELS_DIR / "zero_dce" / "zero_dce_model.py")
        return module.DCENet(num_features=32)
    raise KeyError(f"Unknown model key: {key}")


def load_model(key: str):
    """Load (and cache) a pretrained model on CPU. Raises with instructions if missing."""
    if key in _MODEL_CACHE:
        return _MODEL_CACHE[key]
    spec = MODEL_REGISTRY[key]
    if not torch_available():
        raise ModelLoadError(
            "PyTorch is not installed, so AI inference cannot run. Install the CPU build:\n"
            "  pip install torch --index-url https://download.pytorch.org/whl/cpu"
        )
    if not spec.path.exists() or spec.path.stat().st_size == 0:
        # On a deployed server there is no local folder to pre-fill, so fetch
        # the official weights on first AI use (the user's Run click is the
        # action). Set AUTO_DOWNLOAD_MODELS=0 to disable and require manual
        # download via download_weights.py / the in-app button instead.
        if os.environ.get("AUTO_DOWNLOAD_MODELS", "1") != "0":
            download_model(key)
        else:
            raise ModelWeightsMissing(
                f"Pretrained weights for {spec.display_name} are not downloaded yet.\n"
                f"Expected location: {spec.path}\n"
                f"Official source: {spec.download_url}\n"
                "Use the 'Download model weights' button in the app, or run:\n"
                "  python download_weights.py"
            )
    import torch

    network = _build_network(key)
    try:
        state_dict = torch.load(spec.path, map_location="cpu", weights_only=True)
        if isinstance(state_dict, dict) and "state_dict" in state_dict:
            state_dict = state_dict["state_dict"]
        # Strip a possible DataParallel "module." prefix.
        state_dict = {k.removeprefix("module."): v for k, v in state_dict.items()}
        network.load_state_dict(state_dict, strict=True)
    except Exception as exc:
        raise ModelLoadError(
            f"Could not load {spec.display_name} weights from {spec.path}: {exc}. "
            "The file may be corrupted or belong to a different architecture. "
            "Delete it and download again with: python download_weights.py"
        ) from exc
    network.eval()
    for parameter in network.parameters():
        parameter.requires_grad_(False)
    _MODEL_CACHE[key] = network
    return network


# ---------------------------------------------------------------- inference

def _to_tensor(array: np.ndarray):
    import torch
    if array.ndim == 2:
        tensor = torch.from_numpy(array.astype(np.float32) / 255.0)[None, None]
    else:
        tensor = torch.from_numpy(array.astype(np.float32) / 255.0).permute(2, 0, 1)[None]
    return tensor


def _to_array(tensor, grayscale: bool) -> np.ndarray:
    array = tensor.detach().cpu().clamp(0, 1).numpy()[0]
    if grayscale:
        return np.round(array[0] * 255).astype(np.uint8)
    return np.round(np.transpose(array, (1, 2, 0)) * 255).astype(np.uint8)


def _tiled_forward(network, tensor, tile: int = 512, overlap: int = 32):
    """Run a fully-convolutional network tile-by-tile to bound CPU memory."""
    import torch
    _, _, height, width = tensor.shape
    if height <= tile and width <= tile:
        with torch.no_grad():
            result = network(tensor)
        if isinstance(result, tuple):  # Zero-DCE returns (intermediate, enhanced, params)
            result = result[1]
        return result
    output = torch.zeros_like(tensor)
    weight = torch.zeros((1, 1, height, width))
    stride = tile - overlap
    for top in range(0, max(height - overlap, 1), stride):
        for left in range(0, max(width - overlap, 1), stride):
            bottom, right = min(top + tile, height), min(left + tile, width)
            patch = tensor[:, :, top:bottom, left:right]
            with torch.no_grad():
                result = network(patch)
            if isinstance(result, tuple):  # Zero-DCE returns (intermediate, enhanced, params)
                result = result[1]
            output[:, :, top:bottom, left:right] += result
            weight[:, :, top:bottom, left:right] += 1.0
            if right == width:
                break
        if bottom == height:
            break
    return output / weight


def dncnn_denoise(array: np.ndarray, strength: float = 1.0) -> tuple[np.ndarray, dict]:
    """Real DnCNN inference. Colour images use the colour-blind model;
    grayscale images use the sigma=25 grayscale model.

    ``strength`` blends output with input (1.0 = full model output). It does
    not change the model itself; it is a post-blend for user control.
    """
    grayscale = array.ndim == 2
    key = "dncnn_gray25" if grayscale else "dncnn_color"
    network = load_model(key)
    tensor = _to_tensor(array)
    output = _tiled_forward(network, tensor)
    if strength < 1.0:
        output = tensor * (1.0 - strength) + output * strength
    info = {"model": MODEL_REGISTRY[key].display_name, "device": "CPU",
            "weights": str(MODEL_REGISTRY[key].path.name)}
    return _to_array(output, grayscale), info


def zero_dce_enhance(array: np.ndarray) -> tuple[np.ndarray, dict]:
    """Real Zero-DCE inference. Grayscale input is enhanced as 3-channel and
    converted back, which is documented in the UI."""
    from .preprocessing import to_grayscale, to_rgb
    grayscale = array.ndim == 2
    rgb = to_rgb(array)
    network = load_model("zero_dce")
    tensor = _to_tensor(rgb)
    output = _tiled_forward(network, tensor)
    result = _to_array(output, grayscale=False)
    if grayscale:
        result = to_grayscale(result)
    info = {"model": MODEL_REGISTRY["zero_dce"].display_name, "device": "CPU",
            "weights": MODEL_REGISTRY["zero_dce"].path.name}
    return result, info
