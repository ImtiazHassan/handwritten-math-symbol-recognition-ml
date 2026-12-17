"""Mathematical symbol recognition using either supported model format."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .model_loader import load_math_model
from .preprocessing import preprocess_image


INPUT_SIZE = 28
MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "math_symbol_cnn.pt"
_LABELS_PATH = Path(__file__).resolve().parents[1] / "models" / "math_labels.json"


class MathSymbolCNN(nn.Module):
    """Small convolutional classifier for 28x28 grayscale symbol crops."""

    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((3, 3)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 3 * 3, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.35),
            nn.Linear(128, num_classes),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(images))


_model: MathSymbolCNN | None = None
_classes: tuple[str, ...] = ()


def _validate_processed_image(image: object) -> np.ndarray:
    if not isinstance(image, np.ndarray):
        raise TypeError("image must be a NumPy array")
    if image.shape not in ((INPUT_SIZE, INPUT_SIZE), (INPUT_SIZE, INPUT_SIZE, 1)):
        raise ValueError(
            f"Expected shape ({INPUT_SIZE}, {INPUT_SIZE}) or ({INPUT_SIZE}, {INPUT_SIZE}, 1), "
            f"but received {image.shape}"
        )
    if image.dtype != np.float32:
        raise TypeError("image must have dtype float32")
    if not np.isfinite(image).all():
        raise ValueError("image must contain finite values")
    if np.any(image < 0.0) or np.any(image > 1.0):
        raise ValueError("pixel values must be between 0.0 and 1.0")
    return image[..., 0] if image.ndim == 3 else image


def _load_model() -> tuple[MathSymbolCNN, tuple[str, ...]]:
    """Load the local OffHME checkpoint once and cache the model."""
    global _model, _classes
    if _model is None:
        if not MODEL_PATH.is_file():
            raise FileNotFoundError(
                f"Math recognition model not found at {MODEL_PATH}. "
                "Generate models/math_symbol_cnn.pt before using math recognition."
            )
        checkpoint = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
        if checkpoint.get("input_size") != INPUT_SIZE:
            raise ValueError(
                f"Model expects input size {checkpoint.get('input_size')}, "
                f"but this recognizer expects {INPUT_SIZE}"
            )
        classes = tuple(checkpoint["classes"])
        model = MathSymbolCNN(num_classes=len(classes))
        model.load_state_dict(checkpoint["state_dict"])
        model.eval()
        _model, _classes = model, classes
    return _model, _classes


def supported_labels() -> tuple[str, ...]:
    """Return the labels stored in the local OffHME checkpoint."""
    _, classes = _load_model()
    return classes


def _predict_offhme(image: np.ndarray) -> dict[str, str | float]:
    processed = _validate_processed_image(image)
    model, classes = _load_model()
    tensor = torch.from_numpy(processed.copy()).unsqueeze(0).unsqueeze(0)
    with torch.inference_mode():
        probabilities = torch.softmax(model(tensor), dim=1)[0]
    index = int(probabilities.argmax().item())
    return {"label": classes[index], "confidence": float(probabilities[index].item())}


def predict_symbol(image: object) -> dict[str, str | float]:
    """Predict a symbol using the TensorFlow model and its JSON label map."""
    model = load_math_model()
    if not _LABELS_PATH.is_file():
        raise FileNotFoundError(
            f"math label map is unavailable at {_LABELS_PATH}; "
            "it must contain one label per model output index."
        )

    with _LABELS_PATH.open("r", encoding="utf-8") as handle:
        labels = json.load(handle)
    if not isinstance(labels, list) or not labels:
        raise RuntimeError("math label map must be a non-empty JSON list")

    if isinstance(image, np.ndarray) and image.shape in (
        (INPUT_SIZE, INPUT_SIZE),
        (INPUT_SIZE, INPUT_SIZE, 1),
    ):
        processed = _validate_processed_image(image)[..., np.newaxis]
    else:
        processed = preprocess_image(image, INPUT_SIZE)

    probabilities = np.asarray(model.predict(processed[np.newaxis, ...], verbose=0))[0]
    if probabilities.size != len(labels):
        raise RuntimeError(
            f"model returned {probabilities.size} classes but label map contains {len(labels)} labels"
        )

    index = int(np.argmax(probabilities))
    return {"prediction": str(labels[index]), "confidence": float(probabilities[index])}


def recognize_math(image: object) -> dict[str, str | float]:
    """Return a normalized label/confidence result for a processed image."""
    processed = _validate_processed_image(image)
    if MODEL_PATH.is_file():
        return _predict_offhme(processed)

    result = predict_symbol(image)
    prediction = result.get("prediction", result.get("label"))
    if prediction is None:
        raise RuntimeError("math recognizer returned no prediction")
    return {"label": str(prediction), "confidence": float(result["confidence"])}


__all__ = ["INPUT_SIZE", "predict_symbol", "recognize_math", "supported_labels"]
