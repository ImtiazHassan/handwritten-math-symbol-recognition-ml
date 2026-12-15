"""Train a small CNN for basic handwritten mathematical symbols."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps


def parse_args() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", type=Path, help="Optional folder whose subdirectories are class names")
    parser.add_argument("--samples-per-symbol", type=int, default=400)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=64)
    return parser


def font_paths() -> list[Path]:
    candidates = [
        Path("C:/Windows/Fonts/arial.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        Path("/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf"),
    ]
    return [path for path in candidates if path.is_file()]


def generate_symbol(symbol: str, index: int, fonts: list[Path]) -> np.ndarray:
    rng = np.random.default_rng(index)
    size = 28
    canvas = Image.new("L", (size * 3, size * 3), 255)
    draw = ImageDraw.Draw(canvas)
    font_path = fonts[index % len(fonts)]
    font = ImageFont.truetype(str(font_path), int(rng.integers(46, 64)))
    box = draw.textbbox((0, 0), symbol, font=font)
    text_width = box[2] - box[0]
    text_height = box[3] - box[1]
    x = (canvas.width - text_width) // 2 - box[0] + int(rng.integers(-5, 6))
    y = (canvas.height - text_height) // 2 - box[1] + int(rng.integers(-5, 6))
    draw.text((x, y), symbol, fill=0, font=font)

    angle = float(rng.integers(-12, 13))
    canvas = canvas.rotate(angle, resample=Image.Resampling.BICUBIC, expand=False, fillcolor=255)
    bbox = ImageOps.invert(canvas).getbbox()
    if bbox:
        canvas = canvas.crop(bbox)
    canvas = ImageOps.contain(canvas, (20, 20), Image.Resampling.LANCZOS)
    padded = Image.new("L", (28, 28), 255)
    padded.paste(canvas, ((28 - canvas.width) // 2, (28 - canvas.height) // 2))
    ink = 255 - np.asarray(padded, dtype=np.uint8)
    return (ink.astype(np.float32) / 255.0)[..., np.newaxis]


def load_dataset(dataset_dir: Path) -> tuple[np.ndarray, np.ndarray, list[str]]:
    labels = sorted(path.name for path in dataset_dir.iterdir() if path.is_dir())
    if not labels:
        raise ValueError("dataset directory has no class subdirectories")
    images, targets = [], []
    for class_index, label in enumerate(labels):
        for image_path in (dataset_dir / label).iterdir():
            if image_path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".bmp"}:
                continue
            image = Image.open(image_path).convert("L")
            image = ImageOps.invert(image)
            image = ImageOps.contain(image, (20, 20), Image.Resampling.LANCZOS)
            padded = Image.new("L", (28, 28), 0)
            padded.paste(image, ((28 - image.width) // 2, (28 - image.height) // 2))
            images.append(np.asarray(padded, dtype=np.float32)[..., np.newaxis] / 255.0)
            targets.append(class_index)
    if not images:
        raise ValueError("dataset directory contains no supported images")
    return np.asarray(images), np.asarray(targets, dtype=np.int32), labels


def main() -> None:
    args = parse_args().parse_args()
    try:
        import tensorflow as tf
    except ImportError as exc:
        raise SystemExit("Install TensorFlow: pip install tensorflow") from exc

    if args.dataset_dir:
        x, y, labels = load_dataset(args.dataset_dir)
    else:
        labels = ["+", "-", "×", "÷", "="]
        fonts = font_paths()
        if not fonts:
            raise SystemExit("No usable TrueType font was found for synthetic training")
        images, targets = [], []
        for class_index, symbol in enumerate(labels):
            for index in range(args.samples_per_symbol):
                images.append(generate_symbol(symbol, class_index * args.samples_per_symbol + index, fonts))
                targets.append(class_index)
        x = np.asarray(images, dtype=np.float32)
        y = np.asarray(targets, dtype=np.int32)

    permutation = np.random.default_rng(445).permutation(len(x))
    x, y = x[permutation], y[permutation]
    split = int(len(x) * 0.8)
    x_train, x_test = x[:split], x[split:]
    y_train, y_test = y[:split], y[split:]

    augmentation = tf.keras.Sequential([
        tf.keras.layers.RandomTranslation(0.12, 0.12),
        tf.keras.layers.RandomRotation(0.12),
        tf.keras.layers.RandomZoom(0.12),
    ])
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(28, 28, 1)),
        augmentation,
        tf.keras.layers.Conv2D(32, 3, activation="relu", padding="same"),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Conv2D(64, 3, activation="relu", padding="same"),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(len(labels), activation="softmax"),
    ])
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    model.fit(x_train, y_train, validation_split=0.15, epochs=args.epochs, batch_size=args.batch_size, verbose=1)

    probabilities = model.predict(x_test, verbose=0)
    predictions = np.argmax(probabilities, axis=1)
    accuracy = float(np.mean(predictions == y_test))

    models_dir = Path("models")
    models_dir.mkdir(parents=True, exist_ok=True)
    model.save(models_dir / "math_symbol_model.keras")
    (models_dir / "math_labels.json").write_text(json.dumps(labels, ensure_ascii=False, indent=2), encoding="utf-8")

    report = (
        "Math symbol model evaluation\n"
        f"Training source: {'dataset: ' + str(args.dataset_dir) if args.dataset_dir else 'documented synthetic training set'}\n"
        f"Test samples: {len(y_test)}\n"
        f"Accuracy: {accuracy:.6f}\n"
    )
    Path("results").mkdir(parents=True, exist_ok=True)
    Path("results/math_evaluation.txt").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
