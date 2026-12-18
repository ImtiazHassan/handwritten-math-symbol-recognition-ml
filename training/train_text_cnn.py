"""Train the handwritten character CNN on EMNIST Balanced (PyTorch).

Run from the project folder (after downloading EMNIST, see data/README.md):
    python training/train_text_cnn.py

Steps:
1. Read EMNIST Balanced (47 classes: digits, capitals, 11 lowercase) from
   data/raw/emnist/gzip.zip and fix its stored orientation (images are saved
   transposed).
2. Pass every image through support.preprocessing.preprocess_image, so the
   model trains on exactly what an uploaded photo becomes.
3. Train with augmentation; pick the epoch with the best validation accuracy
   (10% of the official training set). The official test set is used only
   once, at the end.
4. Save models/text_emnist_cnn.pt and results/text_model_evaluation.json.
"""
from __future__ import annotations

import argparse
import gzip
import json
import zipfile
from collections import Counter

import numpy as np
import torch
from sklearn.metrics import f1_score

from common import PROJECT_ROOT, canonicalize, predict_all, to_tensor, train_model
from support.text_model import TextCNN

ZIP_PATH = PROJECT_ROOT / "data/raw/emnist/gzip.zip"
CACHE = PROJECT_ROOT / "data/processed/emnist_balanced_canonical.npz"
MODEL_PATH = PROJECT_ROOT / "models/text_emnist_cnn.pt"
RESULTS_PATH = PROJECT_ROOT / "results/text_model_evaluation.json"
SEED = 445


def read_idx(archive: zipfile.ZipFile, name: str) -> np.ndarray:
    data = gzip.decompress(archive.read(f"gzip/{name}"))
    dims = data[3]
    shape = tuple(int.from_bytes(data[4 + 4 * i:8 + 4 * i], "big") for i in range(dims))
    return np.frombuffer(data, dtype=np.uint8, offset=4 + 4 * dims).reshape(shape)


def load_emnist():
    with zipfile.ZipFile(ZIP_PATH) as archive:
        mapping = archive.read("gzip/emnist-balanced-mapping.txt").decode().split()
        classes = [chr(int(code)) for code in mapping[1::2]]
        parts = {}
        for split in ("train", "test"):
            images = read_idx(archive, f"emnist-balanced-{split}-images-idx3-ubyte.gz")
            labels = read_idx(archive, f"emnist-balanced-{split}-labels-idx1-ubyte.gz")
            parts[split] = (np.ascontiguousarray(images.transpose(0, 2, 1)), labels.astype(np.int64))
    return classes, parts


def canonical_set(images, labels):
    processed = canonicalize(list(images))
    keep = [i for i, p in enumerate(processed) if p is not None]
    return np.stack([processed[i] for i in keep]), labels[keep]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=12)
    args = parser.parse_args()
    torch.manual_seed(SEED)
    torch.set_num_threads(max(1, torch.get_num_threads()))

    classes, parts = load_emnist()
    if CACHE.is_file():
        data = np.load(CACHE)
        x_train, y_train, x_test, y_test = data["x_train"], data["y_train"], data["x_test"], data["y_test"]
        print(f"Loaded preprocessed EMNIST from {CACHE.relative_to(PROJECT_ROOT)}")
    else:
        print("Preprocessing EMNIST with support.preprocessing.preprocess_image ...")
        x_train, y_train = canonical_set(*parts["train"])
        x_test, y_test = canonical_set(*parts["test"])
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(CACHE, x_train=x_train, y_train=y_train, x_test=x_test, y_test=y_test)
    print(f"train {len(x_train)}  test {len(x_test)}  classes {len(classes)}")

    rng = np.random.default_rng(SEED)
    order = rng.permutation(len(x_train))
    n_val = len(x_train) // 10
    val_idx, train_idx = order[:n_val], order[n_val:]

    xt, yt = to_tensor(x_train[train_idx]), torch.from_numpy(y_train[train_idx])
    xv, yv = to_tensor(x_train[val_idx]), torch.from_numpy(y_train[val_idx])
    model = TextCNN(len(classes))
    best_val, best_epoch = train_model(model, xt, yt, xv, yv, epochs=args.epochs)

    x_te, y_te = to_tensor(x_test), torch.from_numpy(y_test)
    pred = predict_all(model, x_te).numpy()
    test_acc = float((pred == y_test).mean())
    macro_f1 = float(f1_score(y_test, pred, average="macro"))
    confusions = Counter(
        (classes[t], classes[p]) for t, p in zip(y_test, pred) if t != p
    ).most_common(10)
    print(f"best epoch {best_epoch}  val acc {best_val:.4f}  TEST acc {test_acc:.4f}  macro F1 {macro_f1:.4f}")

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": model.state_dict(),
        "classes": classes,
        "input_size": 28,
        "dataset": "EMNIST Balanced",
        "best_epoch": best_epoch,
        "val_accuracy": best_val,
        "test_accuracy": test_acc,
    }, MODEL_PATH)
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps({
        "dataset": "EMNIST Balanced (47 classes)",
        "train_images": int(len(train_idx)),
        "validation_images": int(n_val),
        "test_images": int(len(y_test)),
        "epochs_trained": args.epochs,
        "best_epoch": best_epoch,
        "validation_accuracy": round(best_val, 4),
        "test_accuracy": round(test_acc, 4),
        "test_macro_f1": round(macro_f1, 4),
        "most_common_confusions": [
            {"true": t, "predicted": p, "count": c} for (t, p), c in confusions
        ],
        "note": "Test set = official EMNIST Balanced test split, never used for training or model selection.",
    }, indent=2), encoding="utf-8")
    print(f"Saved {MODEL_PATH.relative_to(PROJECT_ROOT)} and {RESULTS_PATH.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
