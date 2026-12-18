"""Train and evaluate a CNN for CROHME offline symbol classification.

Run from the repository root after extracting OffHME symbols:
    python training/train_math_cnn.py

The validation set selects the checkpoint. The test set is evaluated once at
the end and is never used for training or model selection.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix
from torch import nn
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from support.math_model import MathSymbolCNN


DATA_DIR = ROOT / "data/processed/offhme_symbols"
METADATA = DATA_DIR / "metadata.csv"
MODEL_PATH = ROOT / "models/math_symbol_cnn.pt"
REPORT_PATH = DATA_DIR / "evaluation.json"
CONFUSION_PATH = DATA_DIR / "confusion_matrix.csv"
DEFAULT_MIN_TRAIN_SAMPLES = 100
SEED = 445


def select_classes(
    metadata_path: Path = METADATA,
    min_train_samples: int = DEFAULT_MIN_TRAIN_SAMPLES,
) -> tuple[str, ...]:
    """Select labels with enough training examples, in stable order."""
    if min_train_samples < 1:
        raise ValueError("min_train_samples must be at least 1")
    counts: Counter[str] = Counter()
    with metadata_path.open(newline="", encoding="utf-8") as metadata_file:
        for row in csv.DictReader(metadata_file):
            if row["split"] == "train":
                counts[row["label"]] += 1
    classes = tuple(
        sorted(label for label, count in counts.items() if count >= min_train_samples)
    )
    if not classes:
        raise ValueError(
            f"No labels have at least {min_train_samples} training examples"
        )
    return classes


class SymbolDataset(Dataset):
    """Preload the selected 28x28 crops as compact uint8 tensors."""

    def __init__(self, split: str, class_to_index: dict[str, int]) -> None:
        rows = []
        with METADATA.open(newline="", encoding="utf-8") as metadata_file:
            for row in csv.DictReader(metadata_file):
                if row["split"] != split or row["label"] not in class_to_index:
                    continue
                rows.append(row)
        if not rows:
            raise ValueError(f"No selected symbol crops found for split {split!r}")

        self.image_tensor = torch.empty((len(rows), 28, 28), dtype=torch.uint8)
        self.label_tensor = torch.empty(len(rows), dtype=torch.long)
        for index, row in enumerate(rows):
            with Image.open(DATA_DIR / row["crop"]) as image:
                pixels = np.asarray(image.convert("L"), dtype=np.uint8)
            if pixels.shape != (28, 28):
                raise ValueError(f"Unexpected crop size for {row['crop']}: {pixels.shape}")
            self.image_tensor[index] = torch.from_numpy(pixels.copy())
            self.label_tensor[index] = class_to_index[row["label"]]
            if (index + 1) % 10000 == 0:
                print(f"Loaded {index + 1:,} {split} crops...", flush=True)

    def __len__(self) -> int:
        return self.label_tensor.numel()

    def __getitem__(self, index: int):
        image = self.image_tensor[index].to(torch.float32).div_(255.0).unsqueeze(0)
        return image, self.label_tensor[index]


def evaluate(model, loader, device, class_names: tuple[str, ...]):
    model.eval()
    expected: list[int] = []
    predicted: list[int] = []
    with torch.inference_mode():
        for images, labels in loader:
            logits = model(images.to(device))
            predicted.extend(logits.argmax(dim=1).cpu().tolist())
            expected.extend(labels.tolist())
    report = classification_report(
        expected,
        predicted,
        labels=list(range(len(class_names))),
        target_names=list(class_names),
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(expected, predicted, labels=list(range(len(class_names))))
    return report, matrix


def augment_batch(images: torch.Tensor) -> torch.Tensor:
    """Apply small per-image affine changes to training crops only."""
    batch_size = images.size(0)
    angles = (torch.rand(batch_size, device=images.device) * 20.0 - 10.0) * (
        torch.pi / 180.0
    )
    scales = 0.9 + 0.2 * torch.rand(batch_size, device=images.device)
    translations = torch.rand((batch_size, 2), device=images.device) * 0.2 - 0.1
    cosine, sine = torch.cos(angles) * scales, torch.sin(angles) * scales
    theta = torch.zeros((batch_size, 2, 3), device=images.device)
    theta[:, 0, 0], theta[:, 0, 1], theta[:, 0, 2] = cosine, -sine, translations[:, 0]
    theta[:, 1, 0], theta[:, 1, 1], theta[:, 1, 2] = sine, cosine, translations[:, 1]
    grid = nn.functional.affine_grid(theta, images.size(), align_corners=False)
    return nn.functional.grid_sample(
        images, grid, mode="bilinear", padding_mode="zeros", align_corners=False
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument(
        "--min-train-samples",
        type=int,
        default=DEFAULT_MIN_TRAIN_SAMPLES,
        help="minimum training crops required for a label to be included",
    )
    parser.add_argument(
        "--augment", action="store_true", help="apply mild affine augmentation to training crops"
    )
    parser.add_argument(
        "--checkpoint", type=Path, default=MODEL_PATH, help="checkpoint output path"
    )
    args = parser.parse_args()

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    classes = select_classes(min_train_samples=args.min_train_samples)
    class_to_index = {label: index for index, label in enumerate(classes)}

    train_data = SymbolDataset("train", class_to_index)
    val_data = SymbolDataset("val", class_to_index)
    test_data = SymbolDataset("test", class_to_index)
    train_counts = Counter(train_data.label_tensor.tolist())
    class_weights = torch.tensor(
        [1.0 / (train_counts[index] ** 0.5) for index in range(len(classes))],
        dtype=torch.float32,
        device=device,
    )
    class_weights *= len(classes) / class_weights.sum()

    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_data, batch_size=args.batch_size, shuffle=False)
    model = MathSymbolCNN(num_classes=len(classes)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    best_val_accuracy = -1.0
    best_state = None
    best_epoch = 0
    epochs_without_improvement = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        correct = seen = 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            if args.augment:
                images = augment_batch(images)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * labels.size(0)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            seen += labels.size(0)

        val_report, _ = evaluate(model, val_loader, device, classes)
        val_accuracy = val_report["accuracy"]
        print(
            f"Epoch {epoch:02d}/{args.epochs} "
            f"train_loss={epoch_loss / seen:.4f} train_acc={correct / seen:.4f} "
            f"val_acc={val_accuracy:.4f}",
            flush=True,
        )
        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                print("Early stopping: validation accuracy did not improve.")
                break

    if best_state is None:
        raise RuntimeError("Training did not produce a best checkpoint")
    model.load_state_dict(best_state)
    test_report, test_matrix = evaluate(model, test_loader, device, classes)

    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": best_state,
            "classes": list(classes),
            "input_size": 28,
            "best_epoch": best_epoch,
            "validation_accuracy": best_val_accuracy,
            "test_accuracy": test_report["accuracy"],
            "min_train_samples": args.min_train_samples,
        },
        args.checkpoint,
    )
    REPORT_PATH.write_text(
        json.dumps(
            {
                "classes": list(classes),
                "seed": SEED,
                "best_epoch": best_epoch,
                "validation_accuracy": best_val_accuracy,
                "min_train_samples": args.min_train_samples,
                "test": test_report,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    with CONFUSION_PATH.open("w", newline="", encoding="utf-8") as matrix_file:
        writer = csv.writer(matrix_file)
        writer.writerow(["true/pred", *classes])
        for label, row in zip(classes, test_matrix.tolist()):
            writer.writerow([label, *row])

    print(f"Device: {device}")
    print(f"Class count: {len(classes)}")
    print(f"Class order: {classes}")
    print(f"Best epoch: {best_epoch}; validation accuracy: {best_val_accuracy:.4f}")
    print(f"Test accuracy: {test_report['accuracy']:.4f}")
    print(f"Saved model: {args.checkpoint}")
    print(f"Saved evaluation: {REPORT_PATH}")
    print(f"Saved confusion matrix: {CONFUSION_PATH}")


if __name__ == "__main__":
    main()
