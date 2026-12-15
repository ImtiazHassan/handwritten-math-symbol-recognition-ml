"""Reusable image preprocessing for handwritten character models."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError


SUPPORTED_IMAGE_MODES = {"RGB", "RGBA", "L", "I", "F", "P", "1"}


def _to_numpy(image: object) -> np.ndarray:
    if isinstance(image, Image.Image):
        array = np.asarray(image)
    elif isinstance(image, (np.ndarray, list, tuple)):
        array = np.asarray(image)
    elif isinstance(image, (str, Path)):
        try:
            array = np.asarray(Image.open(image).convert("RGB"))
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
            rgb = np.asarray(Image.fromarray(array.astype(np.uint8), mode="RGBA").convert("RGB"))
            array = rgb
        elif array.shape[2] == 3:
            pass
        else:
            raise ValueError("color arrays must contain 1, 3, or 4 channels")
    return array


def preprocess_image(image: object, size: tuple[int, int] = (28, 28)) -> np.ndarray:
    """Convert an uploaded image to a normalized, centered model input.

    Returns float32 pixels in shape ``(height, width, 1)``, with ink represented
    by high values and the background represented by low values.
    """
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

    try:
        import cv2
        blurred = cv2.GaussianBlur(gray, (3, 3), 0)
        _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    except ImportError:
        binary = gray
        binary = np.where(binary < 128, 0, 255).astype(np.uint8)

    ink = 255 - binary
    ys, xs = np.where(ink > 30)
    if len(xs) == 0:
        raise ValueError("image appears blank; no handwriting was detected")

    cropped = ink[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    height, width = size
    scale = min((width - 8) / cropped.shape[1], (height - 8) / cropped.shape[0])
    resized_width = max(1, int(round(cropped.shape[1] * scale)))
    resized_height = max(1, int(round(cropped.shape[0] * scale)))

    cropped_pil = Image.fromarray(cropped).resize((resized_width, resized_height), Image.Resampling.LANCZOS)
    centered = np.zeros((height, width), dtype=np.uint8)
    y_offset = (height - resized_height) // 2
    x_offset = (width - resized_width) // 2
    centered[y_offset:y_offset + resized_height, x_offset:x_offset + resized_width] = np.asarray(cropped_pil)

    normalized = (centered.astype(np.float32) / 255.0)[..., np.newaxis]
    return normalized
