"""Machine-learning backend for handwritten recognition."""

from .preprocessing import preprocess_image
from .recognizer import predict_character
from .math_recognizer import predict_symbol

__all__ = ["preprocess_image", "predict_character", "predict_symbol"]
