"""Evaluate the math CNN on separate isolated-symbol handwriting samples."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from support.math_recognizer import recognize_math


def preprocess_symbol(image: Image.Image) -> np.ndarray:
    """Convert a single symbol image to the recognizer's 28x28 format."""
    gray = image.convert("L")
    pixels = np.asarray(gray, dtype=np.float32)
    corners = np.concatenate(
        (
            pixels[:4, :4].ravel(),
            pixels[:4, -4:].ravel(),
            pixels[-4:, :4].ravel(),
            pixels[-4:, -4:].ravel(),
        )
    )

    # Handle dark-ink-on-white photos and white-ink-on-black crops consistently.
    if float(corners.mean()) > 127.0:
        gray = ImageOps.invert(gray)

    ink = np.asarray(gray, dtype=np.uint8)
    rows, columns = np.where(ink > 24)
    if not rows.size:
        raise ValueError("image contains no visible symbol ink")
    top, bottom = int(rows.min()), int(rows.max())
    left, right = int(columns.min()), int(columns.max())
    gray = gray.crop((left, top, right + 1, bottom + 1))

    width, height = gray.size
    side = max(width, height)
    centered = Image.new("L", (side, side), color=0)
    centered.paste(gray, ((side - width) // 2, (side - height) // 2))
    centered = centered.resize((28, 28), Image.Resampling.LANCZOS)
    return (np.asarray(centered, dtype=np.float32) / 255.0).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True,
                        help="CSV with columns: crop,label")
    parser.add_argument("--output", type=Path,
                        help="Optional JSON report path")
    args = parser.parse_args()

    manifest = args.manifest.resolve()
    with manifest.open("r", newline="", encoding="utf-8") as manifest_file:
        rows = list(csv.DictReader(manifest_file))
    if not rows or not {"crop", "label"}.issubset(rows[0]):
        raise ValueError("Manifest must contain crop and label columns")
    if any(not row["crop"].strip() or not row["label"].strip() for row in rows):
        raise ValueError("Every manifest row must include a crop path and expected label")

    predictions = []
    correct = 0
    for row in rows:
        crop_path = (manifest.parent / row["crop"]).resolve()
        with Image.open(crop_path) as image:
            result = recognize_math(preprocess_symbol(image))
        expected = row["label"].strip()
        is_correct = result["label"] == expected
        correct += int(is_correct)
        predictions.append(
            {
                "crop": str(crop_path),
                "expected": expected,
                "predicted": result["label"],
                "confidence": result["confidence"],
                "correct": is_correct,
            }
        )

    report = {
        "sample_count": len(predictions),
        "correct": correct,
        "accuracy": correct / len(predictions),
        "predictions": predictions,
    }
    rendered = json.dumps(report, indent=2)
    print(rendered)

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
        print(f"\nSaved report: {args.output}")


if __name__ == "__main__":
    main()
