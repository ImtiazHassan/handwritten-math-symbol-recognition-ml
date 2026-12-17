"""Tests for mathematical symbol recognition."""

import numpy as np
import pytest

from support.model_loader import load_math_model
from support.math_recognizer import INPUT_SIZE, predict_symbol, recognize_math


def test_missing_math_model_has_clear_error(monkeypatch):
    monkeypatch.setattr("support.model_loader._math_model", None)
    monkeypatch.setattr("support.model_loader._MATH_MODEL_CANDIDATES", ())
    with pytest.raises(FileNotFoundError, match="math symbol model is unavailable"):
        load_math_model()


def test_prediction_interface_requires_real_model(monkeypatch):
    monkeypatch.setattr(
        "support.math_recognizer.load_math_model",
        lambda: (_ for _ in ()).throw(FileNotFoundError("math model unavailable")),
    )
    with pytest.raises(FileNotFoundError, match="math model unavailable"):
        predict_symbol(object())


def test_valid_processed_image(monkeypatch):
    image = np.zeros((INPUT_SIZE, INPUT_SIZE), dtype=np.float32)
    monkeypatch.setattr(
        "support.math_recognizer.predict_symbol",
        lambda processed: {"prediction": "+", "confidence": 0.95},
    )
    result = recognize_math(image)
    assert result == {"label": "+", "confidence": 0.95}


def test_invalid_input():
    with pytest.raises(TypeError):
        recognize_math([[0, 1], [1, 0]])


def test_invalid_shape():
    image = np.zeros((10, 10), dtype=np.float32)
    with pytest.raises(ValueError):
        recognize_math(image)
