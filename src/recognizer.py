"""Compatibility wrapper for handwritten text recognition."""

from support.text_recognizer import predict_character as _predict_character


def predict_character(image):
    result = _predict_character(image)
    return {
        "prediction": result.character,
        "confidence": float(result.confidence),
    }
