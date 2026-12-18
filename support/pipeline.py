"""End-to-end recognition pipeline."""

from __future__ import annotations

from typing import Literal

from support.math_recognizer import recognize_math
from support.preprocessing import preprocess_image
from support.text_recognizer import predict_character


def run_pipeline(image, mode: Literal["text", "math"]) -> dict[str, object]:
    """Preprocess an image and route it to the requested recognizer."""
    if mode not in ("text", "math"):
        raise ValueError("mode must be 'text' or 'math'")

    processed = preprocess_image(image, size=28)
    if mode == "math":
        result = recognize_math(processed)
        return {
            "label": result["label"],
            "confidence": float(result["confidence"]),
        }

    result = predict_character(processed)
    return {
        "text": result.character,
        "confidence": float(result.confidence),
    }
