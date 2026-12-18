"""Character recognition backed by a trained Keras model."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import model_loader
from .model_loader import load_character_model
from .preprocessing import preprocess_image

_MODEL_DIR = Path(__file__).resolve().parents[1] / "models"
_LABELS_CANDIDATES = (
    _MODEL_DIR / "character_labels.json",
    _MODEL_DIR / "emnist_labels.json",
)


def character_model_available() -> bool:
    """Return True when a trained character model and its label map are present."""
    has_model = any(path.is_file() for path in model_loader._CHARACTER_MODEL_CANDIDATES)
    has_labels = any(path.is_file() for path in _LABELS_CANDIDATES)
    return has_model and has_labels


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


_INPUT_SIZE = 28


def _as_model_input(image: object) -> np.ndarray:
    """Use an already processed array as is; preprocess anything else.

    ``run_pipeline`` passes arrays that ``preprocess_image`` already produced.
    Preprocessing them a second time fails (and would invert the colours).
    """
    if (
        isinstance(image, np.ndarray)
        and image.dtype == np.float32
        and image.shape in ((_INPUT_SIZE, _INPUT_SIZE), (_INPUT_SIZE, _INPUT_SIZE, 1))
    ):
        processed = image
    else:
        processed = np.asarray(preprocess_image(image), dtype=np.float32)
    # The CNN expects one channel: (28, 28, 1).
    return processed if processed.ndim == 3 else processed[..., np.newaxis]


def predict_character(image: object) -> dict:
    """Predict one isolated handwritten character."""
    model = load_character_model()
    labels = _load_labels()
    processed = _as_model_input(image)

    probabilities = np.asarray(model.predict(processed[np.newaxis, ...], verbose=0))[0]
    if probabilities.size != len(labels):
        raise RuntimeError(
            f"model returned {probabilities.size} classes but label map contains {len(labels)} labels"
        )

    index = int(np.argmax(probabilities))
    confidence = float(probabilities[index])
    return {"prediction": labels[index], "confidence": confidence}
