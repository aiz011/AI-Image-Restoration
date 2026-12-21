"""Zero-DCE (DCE-Net) architecture - Guo et al., "Zero-Reference Deep Curve
Estimation for Low-Light Image Enhancement", CVPR 2020.

Weight-compatible with the authors' official pretrained snapshot
``Epoch99.pth`` (https://github.com/li-chongyi/Zero-DCE). The network is a
lightweight 7-layer CNN (~79K parameters) with skip connections that
estimates 24 pixel-wise curve-parameter maps (8 iterations x RGB). The
enhancement itself is the differentiable light-enhancement curve

    LE(x, A) = x + A * (x^2 - x)

applied 8 times. Attribute names (``e_conv1`` ... ``e_conv7``) match the
official state dict exactly, so weights load with ``strict=True``.

Licence note: the authors release Zero-DCE for academic / non-commercial
use under CC BY-NC 4.0. See docs/MODEL_LICENSES.md.
"""
from __future__ import annotations

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "Zero-DCE requires PyTorch. Install the CPU build with:\n"
        "  pip install torch --index-url https://download.pytorch.org/whl/cpu"
    ) from exc


class DCENet(nn.Module):
    """DCE-Net: estimates pixel-wise curve parameters for low-light enhancement."""

    def __init__(self, num_features: int = 32):
        super().__init__()
        self.relu = nn.ReLU(inplace=True)
        self.e_conv1 = nn.Conv2d(3, num_features, 3, 1, 1, bias=True)
        self.e_conv2 = nn.Conv2d(num_features, num_features, 3, 1, 1, bias=True)
        self.e_conv3 = nn.Conv2d(num_features, num_features, 3, 1, 1, bias=True)
        self.e_conv4 = nn.Conv2d(num_features, num_features, 3, 1, 1, bias=True)
        self.e_conv5 = nn.Conv2d(num_features * 2, num_features, 3, 1, 1, bias=True)
        self.e_conv6 = nn.Conv2d(num_features * 2, num_features, 3, 1, 1, bias=True)
        self.e_conv7 = nn.Conv2d(num_features * 2, 24, 3, 1, 1, bias=True)

    def forward(self, x: "torch.Tensor"):
        x1 = self.relu(self.e_conv1(x))
        x2 = self.relu(self.e_conv2(x1))
        x3 = self.relu(self.e_conv3(x2))
        x4 = self.relu(self.e_conv4(x3))
        x5 = self.relu(self.e_conv5(torch.cat([x3, x4], dim=1)))
        x6 = self.relu(self.e_conv6(torch.cat([x2, x5], dim=1)))
        curve_params = torch.tanh(self.e_conv7(torch.cat([x1, x6], dim=1)))

        params = torch.split(curve_params, 3, dim=1)  # 8 x (RGB)
        enhanced = x
        intermediate = x
        for i, a in enumerate(params):
            enhanced = enhanced + a * (torch.pow(enhanced, 2) - enhanced)
            if i == 3:
                intermediate = enhanced
        return intermediate, enhanced, curve_params
