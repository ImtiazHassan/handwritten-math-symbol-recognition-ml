"""Model loading and cache management."""

from __future__ import annotations

from pathlib import Path
from typing import Any

# Relative to the repository, so the app works from any working directory.
_MODEL_DIR = Path(__file__).resolve().parents[1] / "models"
_CHARACTER_MODEL_CANDIDATES = (
    _MODEL_DIR / "character_model.keras",
    _MODEL_DIR / "emnist_cnn.keras",
)
_MATH_MODEL_CANDIDATES = (
    _MODEL_DIR / "math_symbol_model.keras",
    _MODEL_DIR / "math_model.keras",
)
_character_model: Any = None
_math_model: Any = None


def _load_one(candidates: tuple[Path, ...], kind: str) -> Any:
    for path in candidates:
        if path.is_file():
            try:
                from tensorflow import keras
                return keras.models.load_model(path)
            except Exception as exc:
                raise RuntimeError(f"failed to load {kind} model from '{path}': {exc}") from exc
    names = " or ".join(str(path) for path in candidates)
    raise FileNotFoundError(
        f"{kind} model is unavailable. Train a model or place it at {names}. "
        "No prediction can be performed without a real model."
    )


def load_character_model() -> Any:
    global _character_model
    if _character_model is None:
        _character_model = _load_one(_CHARACTER_MODEL_CANDIDATES, "character")
    return _character_model


def load_math_model() -> Any:
    global _math_model
    if _math_model is None:
        _math_model = _load_one(_MATH_MODEL_CANDIDATES, "math symbol")
    return _math_model
