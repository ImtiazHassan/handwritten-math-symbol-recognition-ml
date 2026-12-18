"""Tests for image preprocessing."""

import numpy as np
import pytest
from PIL import Image

from support.preprocessing import preprocess_image


def test_preprocess_grayscale_image():
    image = Image.new("L", (64, 48), 255)
    pixels = image.load()
    for x in range(20, 44):
        for y in range(14, 34):
            pixels[x, y] = 0
    result = preprocess_image(image)
    assert result.shape == (28, 28)
    assert result.dtype == np.float32
    assert 0.0 <= float(result.min()) <= float(result.max()) <= 1.0


def test_preprocess_accepts_integer_size():
    image = np.full((40, 60, 3), 255, dtype=np.uint8)
    image[12:28, 20:40] = 0
    result = preprocess_image(image, 32)
    assert result.shape == (32, 32)


def test_preprocess_numpy_rgb_image():
    image = np.full((40, 60, 3), 255, dtype=np.uint8)
    image[12:28, 20:40] = 0
    result = preprocess_image(image)
    assert result.shape == (28, 28)


def test_preprocess_rejects_blank_image():
    with pytest.raises(ValueError, match="No visible handwriting"):
        preprocess_image(np.full((28, 28), 255, dtype=np.uint8))


def test_preprocess_rejects_invalid_input():
    with pytest.raises(TypeError):
        preprocess_image(object())


def test_preprocess_rejects_empty_array():
    with pytest.raises(ValueError, match="empty"):
        preprocess_image(np.array([]))
