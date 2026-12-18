"""Split one handwritten line into single symbols, read left to right.

Owner: Muntaha. Both models recognize *one* character or symbol at a time. To
decode a line from a student's notes or a photo of the board, the app cuts the
line into symbol crops with this module and sends each crop to
``run_pipeline``. Each crop is a raw image (dark ink on white); the agreed
preprocessing still happens inside the pipeline.

Limits (stated in the README): one line at a time, no fractions or
superscripts, and touching (cursive) letters stay as one crop.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from PIL import Image, ImageOps

# Components smaller than this share of the largest component are treated as
# dust or paper texture. Dots of "i", "j" and "÷" are well above it.
NOISE_RATIO = 0.01
MIN_COMPONENT_PX = 6
# Two parts belong to one symbol when their x-ranges overlap by at least this
# share of the narrower part: the bars of "=", the dots of "÷", "i" and "j".
MERGE_OVERLAP = 0.3
# A gap wider than this share of the letter height starts a new word. Letter
# height is the 75th percentile of symbol heights, so short symbols such as
# "=" and "-" do not shrink it, and narrow ones such as "1" do not matter.
SPACE_RATIO = 0.6
# A symbol taller than this many median heights suggests several lines.
MULTILINE_RATIO = 2.4
MAX_SYMBOLS = 40
PADDING_RATIO = 0.18


@dataclass
class Symbol:
    """One symbol cut from the line."""

    image: Image.Image  # dark ink on white, grayscale, with a margin
    box: tuple[int, int, int, int]  # (left, top, right, bottom) in the line image
    space_before: bool = False


@dataclass
class Segmentation:
    """Result of :func:`segment_line`."""

    symbols: list[Symbol] = field(default_factory=list)
    light_on_dark: bool = False
    warnings: list[str] = field(default_factory=list)


def to_dark_on_light(image: Image.Image) -> tuple[np.ndarray, bool]:
    """Return a grayscale array with dark ink on a light background.

    Chalk on a blackboard (light ink on a dark background) is inverted, so the
    rest of the system always receives the usual pen-on-paper look. The
    background is estimated from the border pixels.
    """
    gray = np.asarray(ImageOps.exif_transpose(image).convert("L"), dtype=np.uint8)
    border = np.concatenate((gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]))
    light_on_dark = float(np.median(border)) < 110.0
    if light_on_dark:
        gray = 255 - gray
    return gray, light_on_dark


def ink_mask(gray: np.ndarray) -> np.ndarray:
    """Return a boolean mask of ink pixels for a dark-on-light grayscale array."""
    import cv2

    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    threshold, mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    # Otsu always finds a split, even on a blank page. Require real contrast.
    if float(blurred.max()) - float(blurred.min()) < 40.0:
        return np.zeros(gray.shape, dtype=bool)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((2, 2), np.uint8))
    return mask > 0


def _component_boxes(mask: np.ndarray) -> list[tuple[int, int, int, int]]:
    import cv2

    count, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if count <= 1:
        return []
    areas = stats[1:, cv2.CC_STAT_AREA]
    keep_from = max(MIN_COMPONENT_PX, NOISE_RATIO * float(areas.max()))
    boxes = []
    for x, y, w, h, area in stats[1:]:
        if area >= keep_from:
            boxes.append((int(x), int(y), int(x + w), int(y + h)))
    return boxes


def _merge_columns(boxes: list[tuple[int, int, int, int]]) -> list[tuple[int, int, int, int]]:
    """Merge parts that sit above each other into one symbol box."""
    merged: list[list[int]] = []
    for x0, y0, x1, y1 in sorted(boxes):
        if merged:
            mx0, my0, mx1, my1 = merged[-1]
            overlap = min(x1, mx1) - max(x0, mx0)
            narrower = max(1, min(x1 - x0, mx1 - mx0))
            if overlap >= MERGE_OVERLAP * narrower:
                merged[-1] = [min(x0, mx0), min(y0, my0), max(x1, mx1), max(y1, my1)]
                continue
        merged.append([x0, y0, x1, y1])
    return [tuple(box) for box in merged]  # type: ignore[misc]


def _crop_symbol(gray: np.ndarray, box: tuple[int, int, int, int], line_height: int) -> Image.Image:
    x0, y0, x1, y1 = box
    crop = gray[y0:y1, x0:x1]
    pad = max(2, int(round(PADDING_RATIO * max(crop.shape[0], crop.shape[1], line_height // 2))))
    padded = np.full((crop.shape[0] + 2 * pad, crop.shape[1] + 2 * pad), 255, dtype=np.uint8)
    padded[pad:pad + crop.shape[0], pad:pad + crop.shape[1]] = crop
    return Image.fromarray(padded, mode="L")


def segment_line(image: Image.Image, max_symbols: int = MAX_SYMBOLS) -> Segmentation:
    """Cut one handwritten line into symbol images, ordered left to right."""
    gray, light_on_dark = to_dark_on_light(image)
    result = Segmentation(light_on_dark=light_on_dark)

    boxes = _merge_columns(_component_boxes(ink_mask(gray)))
    if not boxes:
        result.warnings.append("No handwriting was found in the selected area.")
        return result

    if len(boxes) > max_symbols:
        result.warnings.append(
            f"Found {len(boxes)} symbols; only the first {max_symbols} are decoded. Select a shorter line."
        )
        boxes = boxes[:max_symbols]

    heights = np.array([y1 - y0 for _, y0, _, y1 in boxes], dtype=float)
    median_height = float(np.median(heights))
    letter_height = float(np.percentile(heights, 75))
    line_height = int(max(heights))

    if len(boxes) > 1 and float(heights.max()) > MULTILINE_RATIO * median_height:
        result.warnings.append(
            "The selection looks like more than one line. Crop a single line for the best result."
        )

    previous_right = None
    for box in boxes:
        gap = None if previous_right is None else box[0] - previous_right
        space = gap is not None and gap > SPACE_RATIO * max(letter_height, 1.0)
        result.symbols.append(Symbol(_crop_symbol(gray, box, line_height), box, space_before=space))
        previous_right = box[2]
    return result


def as_paper_image(image: Image.Image) -> Image.Image:
    """Return ``image`` as dark ink on light paper (chalkboard photos are inverted)."""
    gray, _ = to_dark_on_light(image)
    return Image.fromarray(gray, mode="L")


__all__ = ["Segmentation", "Symbol", "as_paper_image", "ink_mask", "segment_line", "to_dark_on_light"]
