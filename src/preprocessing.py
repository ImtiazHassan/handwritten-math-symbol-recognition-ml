"""Compatibility preprocessing interface for the Streamlit frontend."""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image, ImageOps


def preprocess_image(image, size: int = 28) -> np.ndarray:
    if hasattr(image, "convert"):
        pil_image = ImageOps.exif_transpose(image).convert("L")
    elif isinstance(image, np.ndarray):
        pil_image = Image.fromarray(image).convert("L")
    else:
        raise TypeError("image must be a PIL image or NumPy array")

    pixels = np.asarray(pil_image, dtype=np.float32)
    corner_side = max(1, min(pixels.shape) // 10)
    corners = np.concatenate(
        (
            pixels[:corner_side, :corner_side].ravel(),
            pixels[:corner_side, -corner_side:].ravel(),
            pixels[-corner_side:, :corner_side].ravel(),
            pixels[-corner_side:, -corner_side:].ravel(),
        )
    )
    background = float(np.median(corners))
    if background > 127.0:
        ink_strength = np.clip(background - pixels, 0.0, 255.0)
    else:
        ink_strength = np.clip(pixels - background, 0.0, 255.0)

    ink = np.where(ink_strength > 24, 255, 0).astype(np.uint8)
    coordinates = cv2.findNonZero(ink)
    if coordinates is None:
        raise ValueError("No visible handwriting was detected in the image.")

    x, y, width, height = cv2.boundingRect(coordinates)
    crop = np.rint(ink_strength[y : y + height, x : x + width]).astype(np.uint8)
    side = max(width, height)
    square = np.zeros((side, side), dtype=np.uint8)
    y_offset = (side - height) // 2
    x_offset = (side - width) // 2
    square[y_offset : y_offset + height, x_offset : x_offset + width] = crop
    resized = cv2.resize(square, (int(size), int(size)), interpolation=cv2.INTER_LANCZOS4)
    return (resized.astype(np.float32) / 255.0).astype(np.float32)
