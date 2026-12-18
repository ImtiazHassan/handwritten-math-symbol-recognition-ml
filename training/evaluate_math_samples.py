"""Evaluate the math CNN on separate isolated-symbol handwriting samples."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from support.math_recognizer import recognize_math, supported_labels


def validate_expected_labels(
    expected_labels: list[str], model_labels: tuple[str, ...]
) -> None:
    """Reject manifest labels that the checkpoint cannot predict."""
    unsupported = sorted(set(expected_labels) - set(model_labels))
    if unsupported:
        raise ValueError(
            "Manifest contains labels unsupported by this model: "
            + ", ".join(unsupported)
        )


def summarize_metrics(expected: list[str], predicted: list[str]) -> dict[str, object]:
    """Build accuracy, per-class scores, and a confusion matrix."""
    if not expected or len(expected) != len(predicted):
        raise ValueError("expected and predicted labels must be non-empty and equal in length")

    labels = sorted(set(expected) | set(predicted))
    pairs = Counter(zip(expected, predicted))
    per_class: dict[str, dict[str, int | float]] = {}
    for label in labels:
        true_positive = pairs[(label, label)]
        support = sum(count for (actual, _), count in pairs.items() if actual == label)
        predicted_count = sum(count for (_, guess), count in pairs.items() if guess == label)
        precision = true_positive / predicted_count if predicted_count else 0.0
        recall = true_positive / support if support else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )
        per_class[label] = {
            "support": support,
            "predicted_count": predicted_count,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }

    correct = sum(pairs[(label, label)] for label in labels)
    return {
        "accuracy": correct / len(expected),
        "macro_precision": sum(item["precision"] for item in per_class.values())
        / len(labels),
        "macro_recall": sum(item["recall"] for item in per_class.values()) / len(labels),
        "macro_f1": sum(item["f1"] for item in per_class.values()) / len(labels),
        "per_class": per_class,
        "confusion_matrix": {
            "labels": labels,
            "counts": [
                [pairs[(actual, guess)] for guess in labels]
                for actual in labels
            ],
        },
    }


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

    background = float(np.median(corners))
    if background > 127.0:
        ink_strength = np.clip(background - pixels, 0.0, 255.0)
    else:
        ink_strength = np.clip(pixels - background, 0.0, 255.0)
    ink = np.rint(ink_strength).astype(np.uint8)
    rows, columns = np.where(ink > 24)
    if not rows.size:
        raise ValueError("image contains no visible symbol ink")
    top, bottom = int(rows.min()), int(rows.max())
    left, right = int(columns.min()), int(columns.max())
    gray = Image.fromarray(ink).crop((left, top, right + 1, bottom + 1))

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

    expected_labels = [row["label"].strip() for row in rows]
    validate_expected_labels(expected_labels, supported_labels())

    predictions = []
    correct = 0
    for row, expected in zip(rows, expected_labels):
        crop_path = (manifest.parent / row["crop"]).resolve()
        with Image.open(crop_path) as image:
            result = recognize_math(preprocess_symbol(image))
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

    metrics = summarize_metrics(
        [sample["expected"] for sample in predictions],
        [sample["predicted"] for sample in predictions],
    )
    report = {
        "sample_count": len(predictions),
        "correct": correct,
        **metrics,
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
