"""Mathematical symbol recognition using the trained OffHME CNN."""

from pathlib import Path

import numpy as np
import torch

from support.math_model import MathSymbolCNN


INPUT_SIZE = 28
MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "math_symbol_cnn.pt"

_model: MathSymbolCNN | None = None
_classes: tuple[str, ...] = ()


def _load_model() -> tuple[MathSymbolCNN, tuple[str, ...]]:
    """Load the local checkpoint once and cache the model for later calls."""
    global _model, _classes
    if _model is None:
        if not MODEL_PATH.is_file():
            raise FileNotFoundError(
                f"Math recognition model not found at {MODEL_PATH}. "
                "Generate it by running `python training/train_math_cnn.py`."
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
    """Return the labels stored in the loaded model checkpoint."""
    _, classes = _load_model()
    return classes


def recognize_math(image: np.ndarray) -> dict[str, str | float]:
    """Predict one label from a preprocessed 28x28 grayscale image.

    Input pixels must be float32 values in [0, 1], with white ink on a black
    background, matching ``support.preprocessing.preprocess_image``.
    """
    if not isinstance(image, np.ndarray):
        raise TypeError("image must be a NumPy array")
    if image.shape != (INPUT_SIZE, INPUT_SIZE):
        raise ValueError(
            f"Expected shape ({INPUT_SIZE}, {INPUT_SIZE}), but received {image.shape}"
        )
    if image.dtype != np.float32:
        raise TypeError("image must have dtype float32")
    if not np.isfinite(image).all():
        raise ValueError("image must contain finite values")
    if np.any(image < 0.0) or np.any(image > 1.0):
        raise ValueError("pixel values must be between 0.0 and 1.0")

    model, classes = _load_model()
    tensor = torch.from_numpy(image.copy()).unsqueeze(0).unsqueeze(0)
    with torch.inference_mode():
        probabilities = torch.softmax(model(tensor), dim=1)[0]
    index = int(probabilities.argmax().item())
    return {
        "label": classes[index],
        "confidence": float(probabilities[index].item()),
    }
