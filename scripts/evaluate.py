"""Benchmark every method on the synthetic samples (known ground truth).

Writes outputs/evaluation_results.csv with real measured MSE/PSNR/SSIM/time.
AI rows appear only if the pretrained weights are downloaded; otherwise the
script says so explicitly instead of inventing AI numbers.

Usage:  python scripts/make_samples.py && python scripts/evaluate.py
"""
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from python import model_manager, pipeline
from python.image_io import load_image_file

EXPERIMENTS = [
    ("denoising", "data/noisy/scene_gaussian25.png", list(pipeline.TASK_METHODS["denoising"])),
    ("denoising", "data/noisy/scene_salt_pepper.png", ["median", "gaussian", "bilateral", "nlm"]),
    ("enhancement", "data/low_light/scene_dark.png", list(pipeline.TASK_METHODS["enhancement"])),
    ("deblurring", "data/test/scene_blur_gaussian.png", ["wiener_gaussian", "unsharp"]),
    ("deblurring", "data/test/scene_blur_motion.png", ["wiener_motion", "unsharp"]),
]


def main() -> int:
    gt_path = ROOT / "data" / "ground_truth" / "scene_clean.png"
    if not gt_path.exists():
        print("Samples not found. Run: python scripts/make_samples.py")
        return 1
    ground_truth = load_image_file(gt_path).array
    rows = []
    for task, rel_path, methods in EXPERIMENTS:
        degraded = load_image_file(ROOT / rel_path).array
        # Baseline: degraded input itself vs ground truth.
        from python.metrics import evaluate
        base = evaluate(ground_truth, degraded)
        rows.append({"task": task, "input": Path(rel_path).name, "method": "INPUT (degraded)",
                     "mse": round(base.mse, 2), "psnr_db": round(base.psnr_db, 2),
                     "ssim": round(base.ssim, 4), "time_s": 0})
        for method in methods:
            try:
                result = pipeline.run_restoration(degraded, task, method, reference=ground_truth)
            except model_manager.ModelWeightsMissing:
                print(f"[skip] {task}/{method}: pretrained weights not downloaded "
                      "(run python download_weights.py)")
                continue
            rows.append({"task": task, "input": Path(rel_path).name,
                         "method": result.method_label,
                         "mse": round(result.quality.mse, 2),
                         "psnr_db": round(result.quality.psnr_db, 2),
                         "ssim": round(result.quality.ssim, 4),
                         "time_s": round(result.processing_time_seconds, 3)})
            print(f"{task:12s} {Path(rel_path).name:28s} {result.method_label:45s} "
                  f"PSNR {result.quality.psnr_db:6.2f} dB  SSIM {result.quality.ssim:.4f}  "
                  f"{result.processing_time_seconds:.2f}s")
    out = ROOT / "outputs" / "evaluation_results.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved {len(rows)} rows to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
