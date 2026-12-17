"""Mathematical symbol recognition backed by a trained Keras model."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .model_loader import load_math_model
from .preprocessing import preprocess_image

INPUT_SIZE = 28
_LABELS_PATH = Path("models/math_labels.json")


def predict_symbol(image: object) -> dict:
    """Predict one isolated mathematical symbol using the trained model."""
    model = load_math_model()
    if not _LABELS_PATH.is_file():
        raise FileNotFoundError(
            "math label map is unavailable. Expected models/math_labels.json "
            "with one label per model output index."
        )

    with _LABELS_PATH.open("r", encoding="utf-8") as handle:
        labels = json.load(handle)
    if not isinstance(labels, list) or not labels:
        raise RuntimeError("math label map must be a non-empty JSON list")

    processed = preprocess_image(image, INPUT_SIZE)
    probabilities = np.asarray(model.predict(processed[np.newaxis, ...], verbose=0))[0]
    if probabilities.size != len(labels):
        raise RuntimeError(
            f"model returned {probabilities.size} classes but label map contains {len(labels)} labels"
        )

    index = int(np.argmax(probabilities))
    return {"prediction": str(labels[index]), "confidence": float(probabilities[index])}


def recognize_math(image: object) -> dict:
    """Return the agreed math recognition dictionary."""
    result = predict_symbol(image)
    return {"label": str(result["prediction"]), "confidence": float(result["confidence"])}


__all__ = ["INPUT_SIZE", "predict_symbol", "recognize_math"]
