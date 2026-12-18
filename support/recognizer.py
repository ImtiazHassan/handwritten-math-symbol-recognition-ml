"""Character recognition backed by a trained Keras model."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .model_loader import load_character_model
from .preprocessing import preprocess_image

_LABELS_CANDIDATES = (
    Path(__file__).resolve().parents[1] / "models" / "character_labels.json",
    Path(__file__).resolve().parents[1] / "models" / "emnist_labels.json",
)


def character_model_available() -> bool:
    """Return whether a character model and matching label map are present."""
    model_paths = (
        Path(__file__).resolve().parents[1] / "models" / "character_model.keras",
        Path(__file__).resolve().parents[1] / "models" / "emnist_cnn.keras",
    )
    return any(
        model_path.is_file() and label_path.is_file()
        for model_path, label_path in zip(model_paths, _LABELS_CANDIDATES)
    )


def _load_labels() -> list[str]:
    for path in _LABELS_CANDIDATES:
        if path.is_file():
            with path.open("r", encoding="utf-8") as handle:
                labels = json.load(handle)
            if isinstance(labels, list) and labels:
                return [str(label) for label in labels]
    raise FileNotFoundError(
        "character label map is unavailable. Expected models/character_labels.json "
        "with one label per model output index."
    )


def predict_character(image: object) -> dict:
    """Predict one isolated handwritten character."""
    model = load_character_model()
    labels = _load_labels()
    processed = np.asarray(preprocess_image(image), dtype=np.float32)
    if processed.shape == (28, 28):
        batch = processed[np.newaxis, ..., np.newaxis]
    elif processed.shape == (28, 28, 1):
        batch = processed[np.newaxis, ...]
    else:
        raise ValueError(f"character model input must be 28x28, received {processed.shape}")

    probabilities = np.asarray(model.predict(batch, verbose=0))[0]
    if probabilities.size != len(labels):
        raise RuntimeError(
            f"model returned {probabilities.size} classes but label map contains {len(labels)} labels"
        )

    index = int(np.argmax(probabilities))
    confidence = float(probabilities[index])
    return {"prediction": labels[index], "confidence": confidence}
