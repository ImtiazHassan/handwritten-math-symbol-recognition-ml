"""Tests for mathematical symbol recognition."""

import numpy as np
import pytest
import torch

from support.math_recognizer import INPUT_SIZE, recognize_math


def test_missing_math_model_has_clear_error(monkeypatch, tmp_path):
    import support.math_recognizer as math_recognizer

    monkeypatch.setattr(math_recognizer, "_model", None)
    monkeypatch.setattr(math_recognizer, "MODEL_PATH", tmp_path / "missing.pt")
    with pytest.raises(FileNotFoundError, match="Math recognition model not found"):
        math_recognizer._load_model()


def test_recognize_math_returns_the_highest_scoring_label(monkeypatch):
    image = np.zeros((INPUT_SIZE, INPUT_SIZE), dtype=np.float32)

    class FakeModel:
        def __call__(self, batch):
            assert tuple(batch.shape) == (1, 1, INPUT_SIZE, INPUT_SIZE)
            return torch.tensor([[0.1, 2.0]], dtype=torch.float32)

    monkeypatch.setattr(
        "support.math_recognizer._load_model",
        lambda: (FakeModel(), ("0", "+")),
    )
    result = recognize_math(image)
    assert result["label"] == "+"
    assert result["confidence"] == pytest.approx(
        torch.softmax(torch.tensor([0.1, 2.0]), dim=0)[1].item()
    )


def test_invalid_input():
    with pytest.raises(TypeError):
        recognize_math([[0, 1], [1, 0]])


def test_invalid_shape():
    image = np.zeros((10, 10), dtype=np.float32)
    with pytest.raises(ValueError):
        recognize_math(image)


def test_invalid_pixel_range():
    image = np.full((INPUT_SIZE, INPUT_SIZE), 1.5, dtype=np.float32)
    with pytest.raises(ValueError, match="between 0.0 and 1.0"):
        recognize_math(image)
