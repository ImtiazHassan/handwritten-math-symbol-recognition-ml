"""End-to-end recognition pipeline."""

from __future__ import annotations

from typing import Literal

from support.math_recognizer import recognize_math
from support.preprocessing import preprocess_image
from support.text_recognizer import predict_character


def run_pipeline(image, mode: Literal["text", "math"]) -> dict[str, object]:
    """Route the original image to the selected character or symbol recognizer."""
    if mode not in ("text", "math"):
        raise ValueError("mode must be 'text' or 'math'")

    if mode == "math":
        processed = preprocess_image(image, size=28)
        result = recognize_math(processed)
        return {
            "label": result["label"],
            "confidence": float(result["confidence"]),
        }

    result = predict_character(image)
    return {
        "text": result.character,
        "confidence": float(result.confidence),
    }
