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

    threshold = np.where(ink_strength > 24, 255, 0).astype(np.uint8)
    component_count, components, stats, _ = cv2.connectedComponentsWithStats(
        threshold, connectivity=8
    )
    if component_count <= 1:
        raise ValueError("No visible handwriting was detected in the image.")

    areas = stats[1:, cv2.CC_STAT_AREA]
    largest_label = int(np.argmax(areas)) + 1
    largest_area = int(stats[largest_label, cv2.CC_STAT_AREA])
    minimum_area = max(3, int(np.ceil(largest_area * 0.02)))
    primary_labels = {
        label
        for label in range(1, component_count)
        if stats[label, cv2.CC_STAT_AREA] >= minimum_area
    }
    primary_labels.add(largest_label)
    proximity = max(2, round(max(threshold.shape) * 0.01))
    retained_labels = set(primary_labels)
    for label in range(1, component_count):
        if label in primary_labels:
            continue
        x, y, width, height, _ = stats[label]
        for primary in primary_labels:
            px, py, pwidth, pheight, _ = stats[primary]
            dx = max(px - (x + width), x - (px + pwidth), 0)
            dy = max(py - (y + height), y - (py + pheight), 0)
            if dx <= proximity and dy <= proximity:
                retained_labels.add(label)
                break

    threshold = np.where(np.isin(components, tuple(retained_labels)), 255, 0).astype(
        np.uint8
    )
    coordinates = cv2.findNonZero(threshold)
    if coordinates is None:
        raise ValueError("No visible handwriting was detected in the image.")

    x, y, width, height = cv2.boundingRect(coordinates)
    crop = np.rint(ink_strength[y : y + height, x : x + width]).astype(np.uint8)
    margin = max(1, round(max(width, height) * 0.1))
    side = max(width, height) + 2 * margin
    square = np.zeros((side, side), dtype=np.uint8)
    y_offset = (side - height) // 2
    x_offset = (side - width) // 2
    square[y_offset : y_offset + height, x_offset : x_offset + width] = crop

    content_size = max(1, size - 4)
    resized = Image.fromarray(square).resize(
        (content_size, content_size), Image.Resampling.LANCZOS
    )
    centered = np.zeros((size, size), dtype=np.uint8)
    offset = (size - content_size) // 2
    centered[offset : offset + content_size, offset : offset + content_size] = np.asarray(resized)
    return (centered.astype(np.float32) / 255.0).astype(np.float32)
