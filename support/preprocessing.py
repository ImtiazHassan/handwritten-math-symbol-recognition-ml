"""Shared image preprocessing utilities."""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image, ImageOps


def preprocess_image(image, size: int = 28) -> np.ndarray:
    """Convert an uploaded image to centered, float32 white-ink/black pixels."""
    if isinstance(size, bool) or not isinstance(size, (int, np.integer)):
        raise TypeError("size must be an integer")
    size = int(size)
    if size <= 0:
        raise ValueError("size must be greater than zero")

    if hasattr(image, "convert"):
        pil_image = ImageOps.exif_transpose(image).convert("L")
    elif isinstance(image, np.ndarray):
        if image.size == 0:
            raise ValueError("image must not be empty")
        if image.ndim == 2:
            array = image
        elif image.ndim == 3 and image.shape[2] in (3, 4):
            pil_image = ImageOps.exif_transpose(
                Image.fromarray(image.astype(np.uint8), mode="RGB" if image.shape[2] == 3 else "RGBA")
            ).convert("L")
            array = None
        else:
            raise TypeError("NumPy image must be 2-D grayscale or 3-D RGB/RGBA")
        if image.ndim == 2:
            pixels = np.asarray(array, dtype=np.float32)
            if pixels.size == 0:
                raise ValueError("image must not be empty")
            if pixels.max() <= 1.0:
                pixels *= 255.0
            pil_image = Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8), mode="L")
    else:
        raise TypeError("image must be a PIL image or NumPy array")

    pixels = np.asarray(pil_image, dtype=np.float32)
    if pixels.size == 0:
        raise ValueError("image must not be empty")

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

    # Ink must be clearly darker than the paper. A fixed cut of 24 grey levels
    # also catches ruled lines and shadows, so use Otsu's automatic threshold
    # when it is stricter, and drop faint marks (ruled lines) below half of it.
    strength = np.clip(ink_strength, 0.0, 255.0).astype(np.uint8)
    otsu, _ = cv2.threshold(strength, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    cutoff = max(24.0, float(otsu))
    ink_strength = np.where(ink_strength >= cutoff / 2.0, ink_strength, 0.0)
    threshold = np.where(ink_strength > cutoff, 255, 0).astype(np.uint8)
    coordinates = cv2.findNonZero(threshold)
    if coordinates is None:
        raise ValueError("No visible handwriting was detected in the image.")

    x, y, width, height = cv2.boundingRect(coordinates)
    crop = np.rint(ink_strength[y : y + height, x : x + width]).astype(np.uint8)
    side = max(width, height)
    square = np.zeros((side, side), dtype=np.uint8)
    y_offset = (side - height) // 2
    x_offset = (side - width) // 2
    square[y_offset : y_offset + height, x_offset : x_offset + width] = crop

    # EMNIST letters keep a small empty border, so leave 2 px around the ink
    # (only when the output is big enough for the border to make sense).
    margin = 2 if size >= 16 else 0
    inner = size - 2 * margin
    resized = cv2.resize(square, (inner, inner), interpolation=cv2.INTER_LANCZOS4)
    output = np.zeros((size, size), dtype=np.uint8)
    output[margin : margin + inner, margin : margin + inner] = resized
    return (output.astype(np.float32) / 255.0).astype(np.float32)
