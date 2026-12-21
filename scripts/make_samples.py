"""Generate reproducible synthetic sample images with known ground truth.

Creates a detailed test scene, then derived noisy / low-light / blurred
versions in data/. Because ground truth is known, PSNR/SSIM measured on
these samples are valid (labelled synthetic in the report - they do not
replace evaluation on SIDD/LOL/BSDS500).
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from python import deblurring, denoising
from python.image_io import save_image


def make_scene(size: int = 512) -> np.ndarray:
    rng = np.random.default_rng(7)
    x = np.linspace(0, 1, size)
    xx, yy = np.meshgrid(x, x)
    scene = np.stack([
        60 + 160 * xx,
        80 + 120 * yy,
        200 - 140 * (xx * yy),
    ], axis=-1)
    # Fine texture so denoising/deblurring have detail to preserve or lose.
    scene += (18 * np.sin(xx * 90) * np.cos(yy * 70))[..., None]
    image = Image.fromarray(np.clip(scene, 0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(image)
    draw.rectangle([60, 60, 200, 200], fill=(230, 90, 60), outline=(255, 255, 255), width=4)
    draw.ellipse([300, 80, 450, 230], fill=(40, 170, 210), outline=(20, 20, 20), width=4)
    draw.polygon([(120, 430), (260, 300), (400, 430)], fill=(70, 190, 110),
                 outline=(255, 255, 0), width=4)
    for _ in range(40):  # small details / text-like marks
        cx, cy = rng.integers(20, size - 20, 2)
        draw.rectangle([cx, cy, cx + rng.integers(4, 26), cy + rng.integers(3, 10)],
                       fill=tuple(rng.integers(0, 255, 3)))
    draw.text((24, size - 34), "AI Image Restoration - synthetic test scene", fill=(255, 255, 255))
    return np.asarray(image)


def main() -> None:
    scene = make_scene()
    save_image(scene, ROOT / "data" / "ground_truth" / "scene_clean.png")
    save_image(scene, ROOT / "data" / "original" / "scene_clean.png")
    save_image(denoising.add_gaussian_noise(scene, sigma=25), ROOT / "data" / "noisy" / "scene_gaussian25.png")
    save_image(denoising.add_salt_pepper_noise(scene, amount=0.04), ROOT / "data" / "noisy" / "scene_salt_pepper.png")
    low_light = np.clip((scene.astype(np.float64) / 255.0) ** 2.2 * 255 * 0.55, 0, 255).astype(np.uint8)
    save_image(low_light, ROOT / "data" / "low_light" / "scene_dark.png")
    save_image(deblurring.simulate_blur(scene, "gaussian", kernel_size=15, sigma=3.0),
               ROOT / "data" / "test" / "scene_blur_gaussian.png")
    save_image(deblurring.simulate_blur(scene, "motion", length=15, angle=0),
               ROOT / "data" / "test" / "scene_blur_motion.png")
    print("Sample images written to data/ (ground truth: data/ground_truth/scene_clean.png)")


if __name__ == "__main__":
    main()
