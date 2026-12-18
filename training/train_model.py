"""Train and evaluate a CNN for EMNIST handwritten characters."""

from __future__ import annotations

import argparse
import json
import string
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, precision_recall_fscore_support
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
EMNIST_BALANCED_LABELS = tuple(string.digits + string.ascii_uppercase + "abdefghnqrt")
EMNIST_LETTERS_LABELS = tuple(string.ascii_lowercase)
SEED = 445


def class_mapping(variant: str) -> tuple[tuple[str, ...], dict[int, int]]:
    """Map TFDS label IDs to character outputs in the selected EMNIST split."""
    if variant == "balanced":
        labels = EMNIST_BALANCED_LABELS
        return labels, {index: index for index in range(len(labels))}
    if variant == "letters":
        labels = EMNIST_LETTERS_LABELS
        return labels, {index + 1: index for index in range(len(labels))}
    raise ValueError(f"unsupported EMNIST variant: {variant}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--variant", default="balanced", choices=("balanced", "letters"))
    return parser.parse_args()


def emnist_to_model_format(images: np.ndarray) -> np.ndarray:
    # EMNIST images are stored transposed; undo that and orient them correctly.
    images = np.transpose(images, (0, 2, 1, 3))
    dark_ink = np.flip(images, axis=2).astype(np.float32) / 255.0
    return 1.0 - dark_ink


def split_train_validation(
    images: np.ndarray, labels: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Create a deterministic, class-stratified validation split."""
    return train_test_split(
        images,
        labels,
        test_size=0.1,
        random_state=SEED,
        stratify=labels,
    )


def main() -> None:
    args = parse_args()
    try:
        import tensorflow as tf
        import tensorflow_datasets as tfds
    except ImportError as exc:
        raise SystemExit("Install TensorFlow and tensorflow-datasets: pip install tensorflow tensorflow-datasets") from exc

    split_name = f"emnist/{args.variant}"
    np.random.seed(SEED)
    tf.keras.utils.set_random_seed(SEED)
    train_ds, test_ds = tfds.load(
        split_name, split=["train", "test"], as_supervised=True
    )
    labels, label_to_index = class_mapping(args.variant)

    def arrays(ds):
        xs, ys = [], []
        for image, label in tfds.as_numpy(ds):
            xs.append(image)
            ys.append(int(label))
        x = emnist_to_model_format(np.asarray(xs, dtype=np.uint8))
        y = np.asarray([label_to_index[int(label)] for label in ys], dtype=np.int32)
        return x, y

    x_train_full, y_train_full = arrays(train_ds)
    x_test, y_test = arrays(test_ds)

    x_train, x_val, y_train, y_val = split_train_validation(
        x_train_full, y_train_full
    )

    augmentation = tf.keras.Sequential([
        tf.keras.layers.RandomTranslation(0.05, 0.05),
        tf.keras.layers.RandomRotation(0.04),
        tf.keras.layers.RandomZoom(0.05),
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
        tf.keras.layers.Dense(len(labels), activation="softmax"),
    ])
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])

    callbacks = [
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=4, restore_best_weights=True
        ),
    ]
    model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=callbacks,
        verbose=1,
    )

    probabilities = model.predict(x_test, batch_size=args.batch_size, verbose=0)
    predictions = np.argmax(probabilities, axis=1)

    accuracy = accuracy_score(y_test, predictions)
    precision, recall, f1, _ = precision_recall_fscore_support(y_test, predictions, average="weighted", zero_division=0)

    labels = list(labels)

    models_dir = ROOT / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    model.save(models_dir / "character_model.keras")
    (models_dir / "character_labels.json").write_text(json.dumps(labels, ensure_ascii=False, indent=2), encoding="utf-8")

    results_dir = ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(12, 12))
    ConfusionMatrixDisplay.from_predictions(y_test, predictions, display_labels=labels, ax=ax, xticks_rotation=90, colorbar=False)
    ax.set_title("EMNIST Character Confusion Matrix")
    fig.tight_layout()
    fig.savefig(results_dir / "character_confusion_matrix.png", dpi=160)
    plt.close(fig)

    report = (
        f"Character model evaluation ({split_name})\n"
        f"Test samples: {len(y_test)}\n"
        f"Accuracy: {accuracy:.6f}\n"
        f"Weighted precision: {precision:.6f}\n"
        f"Weighted recall: {recall:.6f}\n"
        f"Weighted F1: {f1:.6f}\n"
    )
    (results_dir / "evaluation.txt").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
