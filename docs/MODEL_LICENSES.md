# Model Licences & Attribution
## DnCNN
- Paper: Zhang, Zuo, Chen, Meng, Zhang, "Beyond a Gaussian Denoiser:
  Residual Learning of Deep CNN for Image Denoising", IEEE TIP 2017.
- Weights: official KAIR toolbox release v1.0
  (https://github.com/cszn/KAIR/releases) - `dncnn_color_blind.pth`,
  `dncnn_25.pth`, released by the authors for research use.
- This project re-implements the architecture for weight compatibility and
  attributes the authors; check the KAIR/DnCNN repositories for current terms
  before any commercial use.

## Zero-DCE
- Paper: Guo, Li, Guo, Loy, Hou, Kwong, Cong, "Zero-Reference Deep Curve
  Estimation for Low-Light Image Enhancement", CVPR 2020.
- Weights: official `Epoch99.pth` from https://github.com/li-chongyi/Zero-DCE
- Licence: **CC BY-NC 4.0 - academic / non-commercial use only**, per the
  authors' repository. Do not use commercially without their permission.

## This project
Semester coursework. Traditional DIP implementations are original code using
OpenCV/SciPy/NumPy/scikit-image (their own open-source licences apply).

## Bundled weights (verified 2026-12-20)
Downloaded from the official sources above and verified by strict loading
plus real inference on the synthetic benchmark:
- `dncnn_color_blind.pth` (2.6 MB) sha256=dfe11a6b703304df82cdf236f431fc6492766c7b9119d97e943edeb392c710a3
- `dncnn_25.pth` (2.2 MB) sha256=0451a70de9b672ae037270498fbb1c17a1c1c4403785df586ff65df5b858e5b0
- `Epoch99.pth` (313 KB) sha256=a4395acb874f320375d9704997cef874eaaaaa26a1777ceb29a92b70f74c3612
