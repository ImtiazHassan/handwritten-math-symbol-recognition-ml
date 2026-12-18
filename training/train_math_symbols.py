"""Train the math symbol CNN on CROHME 2023 OffHME, using our own preprocessing.

Run from the project folder (after extracting CROHME23.zip, see data/README.md):
    python training/train_math_symbols.py

Differences from training/train_math_cnn.py (Sonali's original script):
- Each symbol is cut from the full-size formula image and passed through
  support.preprocessing.preprocess_image, so the model trains on exactly what
  an uploaded photo becomes (same threshold, centring, border and stroke width).
- Training uses augmentation (rotation, scale, shift, stroke thickness).
Kept the same: the formula-level train/val/test split (seed 445), the
MathSymbolCNN architecture and the checkpoint format read by
support/math_recognizer.py.

Saves models/math_symbol_cnn.pt and results/math_model_evaluation.json.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import f1_score

from common import PROJECT_ROOT, predict_all, to_tensor, train_model
from extract_offhme_symbols import ANNOTATION_DIR, IMAGE_DIR, parse_annotation, split_sources
from support.math_model import MathSymbolCNN
from support.preprocessing import preprocess_image

CACHE = PROJECT_ROOT / "data/processed/offhme_canonical.npz"
MODEL_PATH = PROJECT_ROOT / "models/math_symbol_cnn.pt"
RESULTS_PATH = PROJECT_ROOT / "results/math_model_evaluation.json"
SEED = 445
MIN_EXAMPLES = 200  # same rule as the original: keep labels with >= 200 crops
# Also kept with fewer (>= 100) examples: every digit (9 has only 176 crops)
# and common math operators. Multi-letter names like \sin and \log are left out.
ALWAYS_KEEP = {str(d) for d in range(10)} | {r"\int", r"\pm", r"\geq", r"\gt", r"\in", r"\rightarrow"}
MIN_ALWAYS_KEEP = 100


def crops_from_formula(image_path: str):
    """Return [(label, 28x28 array)] for every symbol box in one formula image."""
    path = Path(image_path)
    annotation = ANNOTATION_DIR / f"{path.stem}.lg"
    if not annotation.exists():
        return []
    labels, boxes = parse_annotation(annotation)
    out = []
    with Image.open(path) as source:
        image = source.convert("L")
        for object_id, x1, y1, x2, y2 in boxes:
            label = labels.get(object_id)
            if label is None:
                continue
            left, right = sorted((x1, x2))
            top, bottom = sorted((y1, y2))
            box = (max(0, int(left)), max(0, int(top)),
                   min(image.width, int(right + 0.999999)), min(image.height, int(bottom + 0.999999)))
            if box[2] <= box[0] or box[3] <= box[1]:
                continue
            crop = image.crop(box)
            # a few pixels of white paper around the symbol, like a photo would have
            canvas = Image.new("L", (crop.width + 6, crop.height + 6), 255)
            canvas.paste(crop, (3, 3))
            try:
                out.append((label, preprocess_image(canvas, 28)))
            except ValueError:
                continue
    return out


def build_cache():
    image_paths = sorted(IMAGE_DIR.glob("*.png"))
    if not image_paths:
        raise FileNotFoundError(f"No OffHME images under {IMAGE_DIR}. Extract CROHME23.zip into data/raw/.")
    splits = split_sources([p.stem for p in image_paths])
    arrays, labels, split_names = [], [], []
    with ProcessPoolExecutor(max_workers=6) as pool:
        for path, crops in zip(image_paths, pool.map(crops_from_formula, map(str, image_paths), chunksize=32)):
            for label, array in crops:
                arrays.append(array)
                labels.append(label)
                split_names.append(splits[path.stem])
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CACHE, x=np.stack(arrays), labels=np.array(labels), split=np.array(split_names))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=15)
    args = parser.parse_args()
    torch.manual_seed(SEED)

    if not CACHE.is_file():
        print("Cutting symbols from OffHME formulas and preprocessing them ...")
        build_cache()
    data = np.load(CACHE)
    x, labels, split = data["x"], data["labels"], data["split"]

    counts = Counter(labels.tolist())
    classes = sorted(
        label for label, n in counts.items()
        if n >= MIN_EXAMPLES or (label in ALWAYS_KEEP and n >= MIN_ALWAYS_KEEP)
    )
    index = {label: i for i, label in enumerate(classes)}
    keep = np.array([label in index for label in labels])
    x, split = x[keep], split[keep]
    y = np.array([index[label] for label in labels[keep]], dtype=np.int64)
    print(f"{len(classes)} classes: {' '.join(classes)}")

    parts = {name: (x[split == name], y[split == name]) for name in ("train", "val", "test")}
    for name, (xs, _) in parts.items():
        print(f"{name}: {len(xs)} symbols")

    train_counts = np.bincount(parts["train"][1], minlength=len(classes)).astype(np.float32)
    weights = torch.from_numpy((train_counts.mean() / train_counts) ** 0.5)  # soften class imbalance

    model = MathSymbolCNN(len(classes))
    best_val, best_epoch = train_model(
        model,
        to_tensor(parts["train"][0]), torch.from_numpy(parts["train"][1]),
        to_tensor(parts["val"][0]), torch.from_numpy(parts["val"][1]),
        epochs=args.epochs, class_weights=weights,
    )

    x_test, y_test = parts["test"]
    pred = predict_all(model, to_tensor(x_test)).numpy()
    test_acc = float((pred == y_test).mean())
    macro_f1 = float(f1_score(y_test, pred, average="macro"))
    per_class = f1_score(y_test, pred, average=None, labels=list(range(len(classes))))
    confusions = Counter((classes[t], classes[p]) for t, p in zip(y_test, pred) if t != p).most_common(10)
    print(f"best epoch {best_epoch}  val acc {best_val:.4f}  TEST acc {test_acc:.4f}  macro F1 {macro_f1:.4f}")

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": model.state_dict(),
        "classes": classes,
        "input_size": 28,
        "dataset": "CROHME 2023 OffHME (symbols cut from formulas, preprocessed with support.preprocessing)",
        "best_epoch": best_epoch,
        "val_accuracy": best_val,
        "test_accuracy": test_acc,
    }, MODEL_PATH)
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps({
        "dataset": "CROHME 2023 OffHME, split by formula image (seed 445)",
        "classes": classes,
        "train_symbols": int(len(parts["train"][1])),
        "validation_symbols": int(len(parts["val"][1])),
        "test_symbols": int(len(y_test)),
        "epochs_trained": args.epochs,
        "best_epoch": best_epoch,
        "validation_accuracy": round(best_val, 4),
        "test_accuracy": round(test_acc, 4),
        "test_macro_f1": round(macro_f1, 4),
        "per_class_f1": {c: round(float(f), 4) for c, f in zip(classes, per_class)},
        "most_common_confusions": [{"true": t, "predicted": p, "count": c} for (t, p), c in confusions],
        "note": "Test formulas are never used for training or model selection.",
    }, indent=2), encoding="utf-8")
    print(f"Saved {MODEL_PATH.relative_to(PROJECT_ROOT)} and {RESULTS_PATH.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
