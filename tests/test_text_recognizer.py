"""Tests for the character recognition backend."""

import numpy as np
import pytest

from support.model_loader import load_character_model
from support.recognizer import predict_character
from support.text_recognizer import predict_character as predict_digit


def test_character_prediction_interface(monkeypatch):
    class FakeModel:
        def predict(self, image, verbose=0):
            assert image.shape == (1, 28, 28, 1)
            return np.array([[0.1, 0.9]])

    monkeypatch.setattr("support.recognizer.load_character_model", lambda: FakeModel())
    monkeypatch.setattr("support.recognizer._load_labels", lambda: ["0", "1"])
    monkeypatch.setattr("support.recognizer.preprocess_image", lambda image: np.zeros((28, 28, 1), dtype=np.float32))

    result = predict_character(object())
    assert result == {"prediction": "1", "confidence": pytest.approx(0.9)}


def test_missing_character_model_has_clear_error(monkeypatch):
    monkeypatch.setattr("support.model_loader._character_model", None)
    monkeypatch.setattr("support.model_loader._CHARACTER_MODEL_CANDIDATES", ())
    with pytest.raises(FileNotFoundError, match="character model is unavailable"):
        load_character_model()


def test_text_recognizer_matches_a_builtin_digit_template(monkeypatch):
    monkeypatch.setattr("support.text_recognizer.character_model_available", lambda: False)
    drawing = "\n".join(
        ("01110", "10001", "10011", "10101", "11001", "10001", "01110")
    )
    result = predict_digit(drawing)
    assert result.character == "0"
    assert result.confidence == 1.0


def test_text_recognizer_uses_trained_model_when_available(monkeypatch):
    monkeypatch.setattr("support.text_recognizer.character_model_available", lambda: True)
    monkeypatch.setattr(
        "support.text_recognizer._predict_trained_character",
        lambda image: {"prediction": "t", "confidence": 0.92},
    )

    result = predict_digit(object())

    assert result.character == "t"
    assert result.confidence == pytest.approx(0.92)
