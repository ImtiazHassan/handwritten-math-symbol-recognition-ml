"""Tests for image preprocessing."""

import numpy as np
import pytest
from PIL import Image

from support.preprocessing import preprocess_image
from training.extract_offhme_symbols import normalized_crop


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


def test_runtime_crop_matches_training_crop_format():
    image = Image.new("L", (64, 48), color=255)
    pixels = image.load()
    for x in range(20, 44):
        for y in range(15, 35):
            pixels[x, y] = 0

    actual = preprocess_image(image)
    expected = np.asarray(normalized_crop(image, (20, 15, 44, 35)), dtype=np.float32) / 255.0

    np.testing.assert_allclose(actual, expected)


def test_preprocess_ignores_remote_dust_when_finding_character_bounds():
    clean = Image.new("L", (320, 240), color=255)
    pixels = clean.load()
    for x in range(155, 160):
        for y in range(70, 180):
            pixels[x, y] = 0
    for x in range(130, 185):
        for y in range(95, 100):
            pixels[x, y] = 0
    noisy = clean.copy()
    noisy_pixels = noisy.load()
    for x, y in ((25, 28), (285, 208), (270, 35)):
        for dx in range(3):
            for dy in range(3):
                noisy_pixels[x + dx, y + dy] = 0

    np.testing.assert_allclose(preprocess_image(noisy), preprocess_image(clean))


def test_preprocess_rejects_blank_image():
    with pytest.raises(ValueError, match="No visible handwriting"):
        preprocess_image(np.full((28, 28), 255, dtype=np.uint8))


def test_preprocess_rejects_invalid_input():
    with pytest.raises(TypeError):
        preprocess_image(object())


def test_preprocess_rejects_empty_array():
    with pytest.raises(ValueError, match="empty"):
        preprocess_image(np.array([]))
