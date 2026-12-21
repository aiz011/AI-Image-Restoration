"""Download the official pretrained DnCNN and Zero-DCE weights.

Usage:
    python download_weights.py            # all models
    python download_weights.py dncnn_color zero_dce

Weights come only from the original authors' releases:
  * DnCNN   - https://github.com/cszn/KAIR/releases (Kai Zhang et al.)
  * Zero-DCE- https://github.com/li-chongyi/Zero-DCE (Guo, Li et al., CC BY-NC 4.0)
Nothing is downloaded unless you run this script or click the button in the app.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from python import model_manager


def main() -> int:
    keys = sys.argv[1:] or list(model_manager.MODEL_REGISTRY)
    failures = 0
    for key in keys:
        if key not in model_manager.MODEL_REGISTRY:
            print(f"Unknown model '{key}'. Choose from {list(model_manager.MODEL_REGISTRY)}")
            failures += 1
            continue
        status = model_manager.model_status(key)
        if status["weights_present"]:
            print(f"[skip] {status['name']} already present ({status['weights_size_mb']} MB)")
            continue
        print(f"[download] {status['name']} from {status['download_url']}")
        try:
            path = model_manager.download_model(key)
            print(f"[ok] saved to {path}  sha256={model_manager.file_sha256(path)}")
        except Exception as exc:
            print(f"[failed] {exc}")
            failures += 1
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
