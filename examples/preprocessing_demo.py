"""Before/after pictures of the preprocessing step (for the report and slides).

Owner: Imtiaz

Run from the project folder:
    python examples/preprocessing_demo.py

It saves examples/preprocessing/before_after.png: one row per image, showing
1. the raw input, 2. the ink found by the threshold, 3. the final 28x28 array
that the recognizers receive.

Inputs:
- Your own photos: put .png / .jpg files in examples/inputs/ (one handwritten
  character or symbol per photo). They are shown first.
- Built-in test images: drawn by this script to show the hard cases (faint
  pencil, dim photo, light ink on dark, off-centre). They are labelled
  "synthetic" in the figure -- they are not real handwriting.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # save to a file, no window needed
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw

# let "from support ..." work when the script is run from any folder
PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT))

from support.preprocessing import (  # noqa: E402
    load_grayscale, make_dark_ink, otsu_threshold, to_ink_mask, preprocess_image,
)

INPUT_DIR = PROJECT / "examples" / "inputs"
OUTPUT_DIR = PROJECT / "examples" / "preprocessing"
SIZE = 28


def add_noise(img, amount, seed):
    # light camera-like noise so the test images are not perfectly clean
    rng = np.random.default_rng(seed)
    arr = np.asarray(img, dtype=np.int16) + rng.normal(0, amount, img.size[::-1])
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def synthetic_images():
    # (title, image) pairs covering the cases preprocess_image must handle
    images = []

    # 1. black pen on white paper, small and in a corner
    img = Image.new("L", (160, 120), 250)
    d = ImageDraw.Draw(img)
    d.line([(20, 20), (60, 20), (35, 75)], fill=20, width=5)
    images.append(("'7' pen, off-centre", add_noise(img, 4, 1)))

    # 2. faint pencil: light grey on white
    img = Image.new("L", (120, 120), 225)
    d = ImageDraw.Draw(img)
    d.line([(60, 20), (58, 100)], fill=170, width=4)
    d.line([(20, 62), (100, 58)], fill=170, width=4)
    images.append(("'+' faint pencil", add_noise(img, 3, 2)))

    # 3. dim photo: dark grey paper, dark ink
    img = Image.new("L", (140, 100), 105)
    d = ImageDraw.Draw(img)
    d.line([(25, 38), (115, 35)], fill=35, width=6)
    d.line([(25, 65), (115, 62)], fill=35, width=6)
    images.append(("'=' dim photo", add_noise(img, 5, 3)))

    # 4. light ink on a dark background (like an EMNIST sample)
    img = Image.new("L", (100, 120), 15)
    d = ImageDraw.Draw(img)
    d.line([(20, 105), (50, 15), (80, 105)], fill=235, width=6)
    d.line([(32, 70), (68, 70)], fill=235, width=6)
    images.append(("'A' light on dark", add_noise(img, 4, 4)))

    # 5. square root sign, thick marker, wide image
    img = Image.new("L", (200, 110), 245)
    d = ImageDraw.Draw(img)
    d.line([(20, 60), (40, 50), (65, 95), (95, 15), (180, 15)], fill=10, width=9)
    images.append(("'√' marker, wide", add_noise(img, 4, 5)))

    return [(title + " (synthetic)", image) for title, image in images]


def own_images():
    # photos the user put in examples/inputs/
    if not INPUT_DIR.exists():
        return []
    files = sorted(
        p for p in INPUT_DIR.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg")
    )
    return [(p.name, Image.open(p)) for p in files]


def main():
    samples = own_images() + synthetic_images()

    fig, axes = plt.subplots(len(samples), 3, figsize=(8, 2.4 * len(samples)))
    axes = np.atleast_2d(axes)
    for col, heading in enumerate(["1. Raw input", "2. Ink found (threshold)",
                                   f"3. Model input ({SIZE}x{SIZE})"]):
        axes[0, col].set_title(heading, fontsize=11, fontweight="bold")

    for row, (title, image) in enumerate(samples):
        raw = load_grayscale(image)
        dark_ink = make_dark_ink(raw)
        threshold = otsu_threshold(dark_ink)
        mask = to_ink_mask(dark_ink, threshold)
        processed = preprocess_image(image, SIZE)

        axes[row, 0].imshow(raw, cmap="gray", vmin=0, vmax=255)
        axes[row, 0].set_ylabel(title, fontsize=9)
        axes[row, 1].imshow(mask, cmap="gray_r")
        axes[row, 1].set_xlabel(f"threshold = {threshold}", fontsize=9)
        axes[row, 2].imshow(processed, cmap="gray", vmin=0, vmax=1)
        for ax in axes[row]:
            ax.set_xticks([])
            ax.set_yticks([])

    fig.tight_layout()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_DIR / "before_after.png"
    fig.savefig(out_path, dpi=120)
    print(f"Saved {out_path.relative_to(PROJECT)} ({len(samples)} images)")


if __name__ == "__main__":
    main()
