"""Text recognition API for the shared support package."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

from .recognizer import predict_character as _predict_character

INPUT_SIZE = 28


def recognize_text(image: object) -> dict:
    """Return the agreed text recognition dictionary."""
    result = _predict_character(image)
    return {"text": str(result["prediction"]), "confidence": float(result["confidence"])}


__all__ = ["INPUT_SIZE", "recognize_text"]


# A Bitmap is a grid of True/False values.
# True means "this cell contains ink"; False means "this cell is background".
Bitmap = list[list[bool]]

# These are the digit examples used for comparison.
#
# Each digit has 7 strings, and each string has 5 characters. Together they
# form a 5-by-7 grid. In each string:
#   - "1" means the digit is drawn in that position.
#   - "0" means that position should be empty.
#
# For example, the first and last rows of 0 are "01110", which draws the
# rounded top and bottom of a zero.
@dataclass(frozen=True)
class CharacterPrediction:
    """A character and model-derived confidence."""

    character: str
    confidence: float


def _to_bitmap(image: object) -> Bitmap:
    """Turn an input image into a grid of True/False values.

    The rest of the program should not need to know whether the input was
    text, a PIL image, or a list of numbers. This function gives all of those
    input types the same format before recognition begins.

    True represents a dark pixel, which is part of the character. False
    represents a light pixel, which is background.
    """
    if isinstance(image, str):
        # A string can be used as a tiny drawing, for example:
        # "01110\n10001\n01110".
        # Dots, spaces, and zeroes are treated as empty background cells.
        rows = [row for row in image.splitlines() if row.strip()]
        if not rows:
            return []
        return [[cell not in " .0" for cell in row] for row in rows]

    if hasattr(image, "convert") and hasattr(image, "size"):
        # A PIL image stores real image pixels. Convert it to grayscale so
        # every pixel has one brightness value from 0 (black) to 255 (white).
        grayscale = image.convert("L")
        width, height = grayscale.size
        pixels = list(grayscale.getdata())
        # A pixel darker than 128 is considered part of the handwriting.
        return [
            [pixels[row * width + column] < 128 for column in range(width)]
            for row in range(height)
        ]

    try:
        # A list such as [[0, 1], [1, 0]] is another possible image format.
        rows = [list(row) for row in image]  # type: ignore[union-attr]
    except TypeError as error:
        raise TypeError("image must be ASCII art, a PIL-like image, or a 2-D sequence") from error

    if not rows or not all(rows):
        return []
    if any(len(row) != len(rows[0]) for row in rows):
        raise ValueError("image must have rows with the same length")
    values = [pixel for row in rows for pixel in row]
    numeric_values = [pixel for pixel in values if isinstance(pixel, (int, float))]
    # If the largest number is 1, we assume the image already uses only 0 and
    # 1. Otherwise, we assume normal grayscale values from 0 to 255.
    binary = bool(numeric_values) and max(numeric_values) <= 1
    bitmap = []
    for row in rows:
        converted = []
        for pixel in row:
            if isinstance(pixel, (tuple, list)):
                # For a color pixel such as (red, green, blue), use its
                # average brightness.
                pixel = sum(pixel) / len(pixel)
            if binary:
                # In a binary image, 1 means ink and 0 means background.
                converted.append(pixel > 0)
            else:
                # In a grayscale image, values below 128 are dark ink.
                converted.append(pixel < 128)
        bitmap.append(converted)
    return bitmap


def _normalize(bitmap: Bitmap, width: int = 5, height: int = 7) -> Bitmap:
    """Make different-sized drawings comparable.

    A person might draw the same digit at different sizes or leave different
    amounts of empty space around it. This function:

    1. Finds the smallest rectangle containing all dark cells.
    2. Removes the empty space outside that rectangle.
    3. Resizes the remaining drawing to a 5-by-7 grid.
    """
    ink = [
        (row_index, column_index)
        for row_index, row in enumerate(bitmap)
        for column_index, value in enumerate(row)
        if value
    ]
    if not ink:
        # No dark cells means the image is blank.
        return []
    top = min(row for row, _ in ink)
    bottom = max(row for row, _ in ink)
    left = min(column for _, column in ink)
    right = max(column for _, column in ink)
    # Removing the empty border means that the digit's position in the
    # original image does not matter as much.
    cropped = [row[left : right + 1] for row in bitmap[top : bottom + 1]]
    source_height = len(cropped)
    source_width = len(cropped[0])
    # Select a source cell for each cell in the new 5-by-7 grid. This is a
    # small, simple resize operation; it does not use a neural network.
    return [
        [
            cropped[min(source_height - 1, row * source_height // height)][
                min(source_width - 1, column * source_width // width)
            ]
            for column in range(width)
        ]
        for row in range(height)
    ]


def _template_bitmap(template: Sequence[str]) -> Bitmap:
    """Turn a digit's strings into the True/False format used for images."""
    return [[cell == "1" for cell in row] for row in template]


def predict_character(image: object) -> CharacterPrediction:
    """Recognize one isolated handwritten character with the trained model."""
    result = _predict_character(image)
    return CharacterPrediction(result["prediction"], result["confidence"])


def predict(image: object) -> str:
    """Return only the predicted digit.

    Use this shorter function when the caller needs an answer such as "8" and
    does not need the matching score. Pass one isolated character image:
    ASCII art, a PIL image, or a 2-D list of pixel values.
    """
    return predict_character(image).character


def predict_text(images: Iterable[object]) -> str:
    """Recognize several separate character images and join the answers.

    The function expects one image per character. For example, three images
    containing 1, 2, and 5 return the string "125". It does not yet split a
    full photograph of a handwritten word into separate characters.
    """
    return "".join(predict(image) for image in images)
