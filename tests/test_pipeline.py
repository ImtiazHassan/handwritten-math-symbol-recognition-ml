"""Tests for the end-to-end pipeline."""

import numpy as np
import pytest
from PIL import Image, ImageDraw

from support import math_recognizer, pipeline, text_recognizer
from support.pipeline import run_pipeline


def make_plus_image():
    # white image with a black "+" sign
    img = Image.new("L", (80, 80), 255)
    draw = ImageDraw.Draw(img)
    draw.line([(40, 15), (40, 65)], fill=0, width=5)
    draw.line([(15, 40), (65, 40)], fill=0, width=5)
    return img


def test_math_mode_returns_recognizer_dictionary(monkeypatch):
    monkeypatch.setattr(math_recognizer, "recognize_math", lambda image: {"label": "+", "confidence": 0.95})
    result = run_pipeline(make_plus_image(), "math")
    assert set(result) == {"label", "confidence"}
    assert isinstance(result["label"], str)
    assert 0.0 <= result["confidence"] <= 1.0


def test_recognizer_receives_agreed_format(monkeypatch):
    # check what the pipeline actually hands to the model
    received = {}

    def fake_recognize(image):
        received["image"] = image
        return {"text": "A", "confidence": 0.9}

    monkeypatch.setattr(text_recognizer, "recognize_text", fake_recognize, raising=False)
    monkeypatch.setattr(text_recognizer, "INPUT_SIZE", 28, raising=False)

    assert run_pipeline(make_plus_image(), "text") == {"text": "A", "confidence": 0.9}
    image = received["image"]
    assert image.shape == (28, 28)
    assert image.dtype == np.float32
    assert 0.0 <= image.min() and image.max() <= 1.0
    assert image[0, 0] == 0.0          # black background
    assert image[14, 14] > 0.5         # white ink in the middle of the "+"


def test_pipeline_uses_each_recognizers_input_size(monkeypatch):
    sizes = []
    monkeypatch.setattr(
        text_recognizer, "recognize_text",
        lambda image: sizes.append(image.shape) or {"text": "x", "confidence": 1.0},
        raising=False,
    )
    monkeypatch.setattr(text_recognizer, "INPUT_SIZE", 32, raising=False)
    run_pipeline(make_plus_image(), "text")
    assert sizes == [(32, 32)]


def test_unknown_mode_raises_value_error():
    with pytest.raises(ValueError, match="mode must be 'text' or 'math'"):
        run_pipeline(make_plus_image(), "music")


def test_blank_image_raises_value_error():
    with pytest.raises(ValueError, match="No visible handwriting"):
        run_pipeline(Image.new("L", (50, 50), 255), "math")


def test_missing_interface_gives_clear_error(monkeypatch):
    monkeypatch.delattr(text_recognizer, "recognize_text", raising=False)
    with pytest.raises(NotImplementedError, match="recognize_text"):
        pipeline.get_recognizer("text")
