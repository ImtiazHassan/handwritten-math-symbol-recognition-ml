"""End-to-end preprocessing and recognition pipeline."""

from __future__ import annotations

from support.math_recognizer import INPUT_SIZE as MATH_INPUT_SIZE
from support.math_recognizer import recognize_math
from support.preprocessing import preprocess_image
from support.text_recognizer import INPUT_SIZE as TEXT_INPUT_SIZE
from support.text_recognizer import recognize_text


def run_pipeline(image: object, mode: str = "text") -> dict:
    """Preprocess a raw image and run the selected recognizer."""
    if not isinstance(mode, str):
        raise ValueError("mode must be 'text' or 'math'")

    normalized_mode = mode.lower().strip()
    if normalized_mode in {"text", "character", "characters"}:
        return recognize_text(preprocess_image(image, TEXT_INPUT_SIZE))
    if normalized_mode in {"math", "symbol", "symbols"}:
        return recognize_math(preprocess_image(image, MATH_INPUT_SIZE))
    raise ValueError("mode must be 'text' or 'math'")


__all__ = ["run_pipeline"]
