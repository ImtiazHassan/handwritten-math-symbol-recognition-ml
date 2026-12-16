"""Tests for image preprocessing."""

import numpy as np
import pytest
from PIL import Image, ImageDraw

from support.preprocessing import preprocess_image


def test_preprocess_image_accepts_pil_image():
    image = Image.new("L", (96, 96), color=255)
    ImageDraw.Draw(image).rectangle((28, 20, 68, 76), fill=0)

    processed = preprocess_image(image)

    assert processed.shape == (28, 28)
    assert processed.dtype == np.float32
    assert 0.0 <= float(processed.min()) <= float(processed.max()) <= 1.0
    assert processed.max() > 0.0


def test_preprocess_image_accepts_normalized_numpy_array():
    image = np.zeros((64, 64), dtype=np.float32)
    image[20:44, 24:40] = 1.0

    processed = preprocess_image(image)

    assert processed.shape == (28, 28)
    assert processed.dtype == np.float32
    assert processed.max() > 0.0


def test_preprocess_image_rejects_blank_image():
    image = Image.new("L", (64, 64), color=255)

    with pytest.raises(ValueError, match="No visible handwriting"):
        preprocess_image(image)


def test_preprocess_image_validates_size():
    image = Image.new("L", (64, 64), color=255)
    ImageDraw.Draw(image).rectangle((20, 20, 44, 44), fill=0)

    with pytest.raises(ValueError, match="greater than zero"):
        preprocess_image(image, size=0)
