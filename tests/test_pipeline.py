"""Tests for the end-to-end pipeline."""

import numpy as np

from support.pipeline import run_pipeline


def test_pipeline_rejects_unknown_mode():
    try:
        run_pipeline(np.zeros((28, 28), dtype=np.float32), "equation")
    except ValueError as error:
        assert str(error) == "mode must be 'text' or 'math'"
    else:
        raise AssertionError("unknown mode should raise ValueError")


def test_pipeline_accepts_math_alias(monkeypatch):
    monkeypatch.setattr("support.pipeline.preprocess_image", lambda image, size: np.zeros((28, 28, 1), dtype=np.float32))
    monkeypatch.setattr("support.pipeline.recognize_math", lambda image: {"label": "+", "confidence": 0.95})

    assert run_pipeline(object(), "math") == {"label": "+", "confidence": 0.95}
