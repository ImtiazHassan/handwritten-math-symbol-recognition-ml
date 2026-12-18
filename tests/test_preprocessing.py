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


def test_ruled_lines_do_not_shrink_the_letter():
    # Blue ruled lines are only slightly darker than the paper; they must not
    # count as ink, or the crop spans the whole page and the letter shrinks.
    from PIL import ImageDraw

    page = Image.new("RGB", (400, 400), (252, 251, 246))
    draw = ImageDraw.Draw(page)
    for y in range(40, 400, 70):
        draw.line([(0, y), (400, y)], fill=(205, 218, 238), width=2)
    draw.line([(150, 300), (200, 110), (250, 300)], fill=(28, 45, 120), width=12)  # an "A"-like shape
    result = preprocess_image(page, 28)
    ink_rows = int((result > 0.3).any(axis=1).sum())
    assert ink_rows >= 24, "the tall letter should fill most of the 28-pixel height"
