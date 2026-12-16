"""Tests for the end-to-end pipeline."""

import numpy as np
from PIL import Image, ImageDraw
import pytest

from support import pipeline
from support.pipeline import run_pipeline


def make_digit_sample() -> Image.Image:
    image = Image.new("L", (96, 96), color=255)
    draw = ImageDraw.Draw(image)
    draw.rectangle((38, 18, 58, 78), fill=0)
    return image


def test_pipeline_runs_text_mode():
    result = run_pipeline(make_digit_sample(), "text")

    assert set(result) == {"text", "confidence"}
    assert isinstance(result["text"], str)
    assert 0.0 <= float(result["confidence"]) <= 1.0


def test_pipeline_runs_math_mode(monkeypatch):
    monkeypatch.setattr(
        pipeline,
        "recognize_math",
        lambda _image: {"label": "+", "confidence": 0.9},
    )
    result = run_pipeline(make_digit_sample(), "math")

    assert set(result) == {"label", "confidence"}
    assert result["label"] == "+"
    assert 0.0 <= float(result["confidence"]) <= 1.0


def test_pipeline_accepts_numpy_input():
    image = np.ones((64, 64), dtype=np.uint8) * 255
    image[20:44, 24:40] = 0

    result = run_pipeline(image, "text")

    assert "text" in result


def test_pipeline_rejects_unknown_mode():
    with pytest.raises(ValueError, match="mode"):
        run_pipeline(make_digit_sample(), "equation")
