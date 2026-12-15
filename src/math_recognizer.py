"""Compatibility wrapper for mathematical symbol recognition."""

from support.math_recognizer import recognize_math


def predict_symbol(image):
    result = recognize_math(image)
    return {
        "prediction": result["label"],
        "confidence": float(result["confidence"]),
    }
