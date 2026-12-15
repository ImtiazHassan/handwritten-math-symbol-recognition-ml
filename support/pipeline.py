"""Backward-compatible end-to-end recognition pipeline."""

from src.math_recognizer import predict_symbol
from src.recognizer import predict_character


def run_pipeline(image: object, mode: str = "text") -> dict:
    mode = mode.lower()
    if mode in {"text", "character", "characters"}:
        return predict_character(image)
    if mode in {"math", "symbol", "symbols"}:
        return predict_symbol(image)
    raise ValueError("mode must be 'text' or 'math'")


__all__ = ["run_pipeline"]
