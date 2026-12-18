"""Train and evaluate a CNN for EMNIST handwritten characters."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, precision_recall_fscore_support


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--variant", default="balanced", choices=("balanced", "letters"))
    return parser.parse_args()


# EMNIST "balanced" classes, in label order: digits, upper case, and the lower
# case letters that do not look like their capitals (c, o, s, ... are merged).
BALANCED_LABELS = list("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabdefghnqrt")


def emnist_to_model_format(images: np.ndarray) -> np.ndarray:
    # EMNIST images are stored transposed. Transposing back is enough: an extra
    # flip would train the model on mirror-image characters.
    images = np.transpose(images, (0, 2, 1, 3))
    return images.astype(np.float32) / 255.0


def label_names(variant: str, num_classes: int) -> list[str]:
    """Readable characters for each class (TFDS only names them "0", "1", ...)."""
    if variant == "balanced":
        if num_classes != len(BALANCED_LABELS):
            raise ValueError(f"expected {len(BALANCED_LABELS)} balanced classes, got {num_classes}")
        return BALANCED_LABELS
    # "letters": class 1 is A ... class 26 is Z; other indices are unused.
    return [chr(ord("A") + i - 1) if 1 <= i <= 26 else "?" for i in range(num_classes)]


def main() -> None:
    args = parse_args()
    try:
        import tensorflow as tf
        import tensorflow_datasets as tfds
    except ImportError as exc:
        raise SystemExit("Install TensorFlow and tensorflow-datasets: pip install tensorflow tensorflow-datasets") from exc

    split_name = f"emnist/{args.variant}"
    (train_ds, test_ds), info = tfds.load(split_name, split=["train", "test"], as_supervised=True, with_info=True)
    num_classes = int(info.features["label"].num_classes)

    def arrays(ds):
        xs, ys = [], []
        for image, label in tfds.as_numpy(ds):
            xs.append(image)
            ys.append(int(label))
        x = emnist_to_model_format(np.asarray(xs, dtype=np.uint8))
        y = np.asarray(ys, dtype=np.int32)
        return x, y

    x_train_full, y_train_full = arrays(train_ds)
    x_test, y_test = arrays(test_ds)

    split = int(len(x_train_full) * 0.9)
    x_train, x_val = x_train_full[:split], x_train_full[split:]
    y_train, y_val = y_train_full[:split], y_train_full[split:]

    augmentation = tf.keras.Sequential([
        tf.keras.layers.RandomTranslation(0.08, 0.08),
        tf.keras.layers.RandomRotation(0.08),
        tf.keras.layers.RandomZoom(0.08),
    ])

    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(28, 28, 1)),
        augmentation,
        tf.keras.layers.Conv2D(32, 3, activation="relu", padding="same"),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Conv2D(64, 3, activation="relu", padding="same"),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dropout(0.35),
        tf.keras.layers.Dense(num_classes, activation="softmax"),
    ])
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])

    early_stop = tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=3, restore_best_weights=True)
    model.fit(x_train, y_train, validation_data=(x_val, y_val), epochs=args.epochs, batch_size=args.batch_size, callbacks=[early_stop], verbose=1)

    probabilities = model.predict(x_test, batch_size=args.batch_size, verbose=0)
    predictions = np.argmax(probabilities, axis=1)

    accuracy = accuracy_score(y_test, predictions)
    precision, recall, f1, _ = precision_recall_fscore_support(y_test, predictions, average="weighted", zero_division=0)

    labels = label_names(args.variant, num_classes)

    models_dir = Path("models")
    models_dir.mkdir(parents=True, exist_ok=True)
    model.save(models_dir / "character_model.keras")
    (models_dir / "character_labels.json").write_text(json.dumps(labels, ensure_ascii=False, indent=2), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(12, 12))
    ConfusionMatrixDisplay.from_predictions(y_test, predictions, display_labels=labels, ax=ax, xticks_rotation=90, colorbar=False)
    ax.set_title("EMNIST Character Confusion Matrix")
    fig.tight_layout()
    fig.savefig("results/character_confusion_matrix.png", dpi=160)
    plt.close(fig)

    Path("results").mkdir(parents=True, exist_ok=True)
    report = (
        f"Character model evaluation ({split_name})\n"
        f"Test samples: {len(y_test)}\n"
        f"Accuracy: {accuracy:.6f}\n"
        f"Weighted precision: {precision:.6f}\n"
        f"Weighted recall: {recall:.6f}\n"
        f"Weighted F1: {f1:.6f}\n"
    )
    Path("results/evaluation.txt").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
