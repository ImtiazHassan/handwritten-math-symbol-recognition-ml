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
    monkeypatch.setattr("support.pipeline.preprocess_image", lambda image, size: np.zeros((28, 28), dtype=np.float32))
    monkeypatch.setattr("support.pipeline.recognize_math", lambda image: {"label": "+", "confidence": 0.95})

    assert run_pipeline(object(), "math") == {"label": "+", "confidence": 0.95}


def test_text_pipeline_passes_original_image_to_character_recognizer(monkeypatch):
    image = object()

    def reject_preprocessing(*_args, **_kwargs):
        raise AssertionError("text pipeline should pass the original image")

    class Prediction:
        character = "t"
        confidence = 0.94

    def predict(received):
        assert received is image
        return Prediction()

    monkeypatch.setattr("support.pipeline.preprocess_image", reject_preprocessing)
    monkeypatch.setattr("support.pipeline.predict_character", predict)

    assert run_pipeline(image, "text") == {"text": "t", "confidence": 0.94}
