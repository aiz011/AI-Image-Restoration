"""DnCNN architecture - Zhang et al., "Beyond a Gaussian Denoiser: Residual
Learning of Deep CNN for Image Denoising", IEEE Trans. Image Processing, 2017.

This implementation is written to be weight-compatible with the official
pretrained models released by the authors in the KAIR toolbox
(https://github.com/cszn/KAIR/releases):
  * dncnn_color_blind.pth - colour, blind noise level, 20 conv layers
  * dncnn_25.pth          - grayscale, Gaussian sigma = 25, 17 conv layers

The released weights have batch-normalisation merged into the convolutions,
so the network is Conv+ReLU blocks with residual learning: the network
predicts the noise map and the clean image is ``input - predicted_noise``.
Layer naming (``model.0``, ``model.2``, ...) matches the released state
dicts exactly, so weights load with ``strict=True``.
"""
from __future__ import annotations

try:
    import torch
    import torch.nn as nn
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "DnCNN requires PyTorch. Install the CPU build with:\n"
        "  pip install torch --index-url https://download.pytorch.org/whl/cpu"
    ) from exc


class DnCNN(nn.Module):
    """Residual denoising CNN.

    Args:
        in_channels: 1 for grayscale models, 3 for colour models.
        num_channels: feature channels per layer (64 in the paper).
        num_layers: total conv layers (17 for fixed-sigma gray, 20 for blind).
    """

    def __init__(self, in_channels: int = 3, num_channels: int = 64, num_layers: int = 20):
        super().__init__()
        if num_layers < 2:
            raise ValueError("DnCNN needs at least 2 layers.")
        layers: list[nn.Module] = [
            nn.Conv2d(in_channels, num_channels, kernel_size=3, padding=1, bias=True),
            nn.ReLU(inplace=True),
        ]
        for _ in range(num_layers - 2):
            layers += [
                nn.Conv2d(num_channels, num_channels, kernel_size=3, padding=1, bias=True),
                nn.ReLU(inplace=True),
            ]
        layers.append(nn.Conv2d(num_channels, in_channels, kernel_size=3, padding=1, bias=True))
        # Attribute name "model" is required for state-dict compatibility.
        self.model = nn.Sequential(*layers)
        self.in_channels = in_channels

    def forward(self, x: "torch.Tensor") -> "torch.Tensor":
        noise = self.model(x)      # residual learning: predict the noise
        return x - noise           # clean image = noisy - noise
