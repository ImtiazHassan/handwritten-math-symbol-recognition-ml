"""Reusable image preprocessing for handwritten character and symbol models."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

SUPPORTED_IMAGE_MODES = {"RGB", "RGBA", "L", "I", "F", "P", "1"}


def _to_numpy(image: object) -> np.ndarray:
    if isinstance(image, Image.Image):
        array = np.asarray(ImageOps.exif_transpose(image))
    elif isinstance(image, (np.ndarray, list, tuple)):
        array = np.asarray(image)
    elif isinstance(image, (str, Path)):
        try:
            with Image.open(image) as opened:
                array = np.asarray(ImageOps.exif_transpose(opened).convert("RGB"))
        except (FileNotFoundError, UnidentifiedImageError, OSError) as exc:
            raise ValueError(f"could not read image file: {image}") from exc
    else:
        raise TypeError("image must be a PIL image, NumPy array, nested pixel sequence, or image path")

    if array.size == 0:
        raise ValueError("image cannot be empty")
    if array.ndim not in (2, 3):
        raise ValueError("image must be a 2-D grayscale or 3-D color array")
    if array.ndim == 3:
        if array.shape[2] == 4:
            array = np.asarray(Image.fromarray(array.astype(np.uint8), mode="RGBA").convert("RGB"))
        elif array.shape[2] == 3:
            pass
        else:
            raise ValueError("color arrays must contain 1, 3, or 4 channels")
    return array


def preprocess_image(image: object, size: int | tuple[int, int] = (28, 28)) -> np.ndarray:
    """Convert an uploaded image to a normalized, centered model input."""
    array = _to_numpy(image)

    if array.ndim == 3:
        pil_image = Image.fromarray(array.astype(np.uint8), mode="RGB").convert("L")
    else:
        if np.issubdtype(array.dtype, np.floating) or array.max() <= 1.0:
            gray = np.clip(array, 0.0, 1.0) * 255.0
        else:
            gray = array
        pil_image = Image.fromarray(gray.astype(np.uint8), mode="L")

    gray = np.asarray(pil_image, dtype=np.uint8)

    pixels = gray.astype(np.float32)
    corner_side = max(1, min(gray.shape) // 10)
    corners = np.concatenate(
        (
            pixels[:corner_side, :corner_side].ravel(),
            pixels[:corner_side, -corner_side:].ravel(),
            pixels[-corner_side:, :corner_side].ravel(),
            pixels[-corner_side:, -corner_side:].ravel(),
        )
    )
    background = float(np.median(corners))
    ink = (
        np.clip(background - pixels, 0.0, 255.0)
        if background > 127.0
        else np.clip(pixels - background, 0.0, 255.0)
    )
    ys, xs = np.where(ink > 24)
    if len(xs) == 0:
        raise ValueError("image appears blank; no handwriting was detected")

    cropped = np.rint(ink[ys.min():ys.max() + 1, xs.min():xs.max() + 1]).astype(np.uint8)
    if isinstance(size, int):
        if size <= 0:
            raise ValueError("size must be a positive integer")
        height = width = size
    else:
        if len(size) != 2 or size[0] <= 0 or size[1] <= 0:
            raise ValueError("size must contain two positive dimensions")
        height, width = size

    scale = min((width - 8) / cropped.shape[1], (height - 8) / cropped.shape[0])
    resized_width = max(1, int(round(cropped.shape[1] * scale)))
    resized_height = max(1, int(round(cropped.shape[0] * scale)))

    cropped_pil = Image.fromarray(cropped).resize(
        (resized_width, resized_height), Image.Resampling.LANCZOS
    )
    centered = np.zeros((height, width), dtype=np.uint8)
    y_offset = (height - resized_height) // 2
    x_offset = (width - resized_width) // 2
    centered[y_offset:y_offset + resized_height, x_offset:x_offset + resized_width] = np.asarray(cropped_pil)

    normalized = (centered.astype(np.float32) / 255.0)[..., np.newaxis]
    return normalized


__all__ = ["preprocess_image"]
