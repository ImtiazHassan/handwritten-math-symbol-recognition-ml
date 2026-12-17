"""Tests for mathematical symbol recognition."""

import pytest

from support.model_loader import load_math_model
from support.math_recognizer import predict_symbol


def test_missing_math_model_has_clear_error(monkeypatch):
    monkeypatch.setattr("support.model_loader._math_model", None)
    monkeypatch.setattr("support.model_loader._MATH_MODEL_CANDIDATES", ())
    with pytest.raises(FileNotFoundError, match="math symbol model is unavailable"):
        load_math_model()


def test_prediction_interface_requires_real_model(monkeypatch):
    monkeypatch.setattr("support.math_recognizer.load_math_model", lambda: (_ for _ in ()).throw(FileNotFoundError("math model unavailable")))
    with pytest.raises(FileNotFoundError, match="math model unavailable"):
        predict_symbol(object())
