"""Read symbols with the shared pipeline and turn the results into a line.

Owner: Muntaha. This is the app's thin layer over ``run_pipeline``: it never
loads a model or preprocesses an image itself. It adds what the app needs on
top of single-symbol recognition: timing, a "mixed" mode for lines such as
``x + 5 = 10``, joining symbols into text, LaTeX output and the verdict for
the handwriting check.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable

from support.pipeline import run_pipeline

MODES = ("text", "math", "mixed")
LOW_CONFIDENCE = 0.60
# Mixed mode asks the math model only when the text model is less sure than this.
MIXED_SWITCH = 0.60
CLEAR_CONFIDENCE = 0.80

Recognizer = Callable[[object, str], dict]

# Different ways people (and keyboards) write the same math symbol.
_EQUIVALENT = {
    "−": "-", "–": "-", "—": "-",
    "*": "×", "✕": "×",
    "/": "÷", "∕": "÷",
}

_LATEX = {
    "×": r"\times", "÷": r"\div", "-": "-", "±": r"\pm", "√": r"\sqrt{\;}",
    "∫": r"\int", "≠": r"\neq", "≤": r"\leq", "≥": r"\geq", "π": r"\pi",
    "∞": r"\infty", "∑": r"\sum", "α": r"\alpha", "β": r"\beta", "θ": r"\theta",
    "{": r"\{", "}": r"\}", "#": r"\#", "$": r"\$", "%": r"\%", "&": r"\&",
    "_": r"\_", "~": r"\sim", "^": r"\hat{}", "\\": r"\backslash",
}

# Pairs that even people mix up, with a tip to make each one distinct.
_LOOKALIKE_TIPS = {
    frozenset({"1", "I"}): "Add a flag at the top of 1, or serifs on I.",
    frozenset({"1", "l"}): "Give 1 a flag at the top; keep l a single tall stroke.",
    frozenset({"0", "O"}): "Write 0 narrower than O, or add a slash through the zero.",
    frozenset({"5", "S"}): "Give 5 a flat top and a sharp corner.",
    frozenset({"2", "Z"}): "Round the top of 2; keep Z straight and angular.",
    frozenset({"6", "b"}): "Close the loop of 6 low and curve its top.",
    frozenset({"9", "g"}): "Keep the tail of 9 straight; g's tail curls.",
    frozenset({"×", "X"}): "Make × smaller and centred on the line.",
    frozenset({"-", "="}): "Leave a clear gap between the two bars of =.",
    frozenset({"+", "t"}): "Cross + in the middle; t crosses near the top.",
    frozenset({"U", "V"}): "Round the bottom of U; make V a sharp point.",
}


@dataclass
class Reading:
    """What the models read for one symbol."""

    prediction: str
    confidence: float
    model: str  # "text" or "math": the model that produced the prediction
    millis: float
    missing: tuple[str, ...] = ()  # models mixed mode could not use (not trained yet)

    @property
    def is_low(self) -> bool:
        return self.confidence < LOW_CONFIDENCE


# Model label names that are not the symbol itself (the math checkpoint stores
# LaTeX-style names such as "\\alpha" and "COMMA").
_LABEL_SYMBOLS = {
    "COMMA": ",", "DOT": ".", "alpha": "α", "beta": "β", "theta": "θ", "pi": "π",
    "sqrt": "√", "div": "÷", "times": "×", "pm": "±", "int": "∫", "sum": "∑",
    "infty": "∞", "neq": "≠", "leq": "≤", "geq": "≥",
}


def display_label(label: object) -> str:
    """Show a model label as the symbol a reader expects (``\\alpha`` → ``α``)."""
    text = str(label).strip()
    return _LABEL_SYMBOLS.get(text.lstrip("\\"), text)


def _prediction_of(result: dict) -> str:
    for key in ("text", "label", "prediction"):
        if key in result:
            return display_label(result[key])
    raise RuntimeError(f"recognizer returned no prediction: {sorted(result)}")


def read_symbol(image: object, mode: str, recognize: Recognizer | None = None) -> Reading:
    """Recognize one raw symbol image.

    ``mode`` is "text", "math" or "mixed". A missing model raises
    ``FileNotFoundError`` with the loader's message so the app can explain how
    to add it.

    Mixed reads the symbol with the text model first and asks the math model
    only when the text model is unsure (below ``MIXED_SWITCH``). The two
    confidences cannot simply be compared: the math model knows only a few
    classes, so it is close to 100 % sure about anything, even a digit, while
    the text model's confidence drops on shapes it has no class for, such as
    "=". If only one model is available, that model is used.
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {', '.join(MODES)}")
    recognize = recognize or run_pipeline

    started = time.perf_counter()
    candidates: list[tuple[str, dict]] = []
    errors: list[Exception] = []
    missing: list[str] = []
    for model in (("text", "math") if mode == "mixed" else (mode,)):
        if mode == "mixed" and candidates and float(candidates[0][1]["confidence"]) >= MIXED_SWITCH:
            break  # the text model is sure; no need to ask the math model
        try:
            candidates.append((model, recognize(image, model)))
        except FileNotFoundError as exc:
            errors.append(exc)
            missing.append(model)
    if not candidates:
        raise errors[0]

    model, best = candidates[-1]  # mixed: the math answer replaces an unsure text answer
    millis = (time.perf_counter() - started) * 1000.0
    return Reading(_prediction_of(best), float(best["confidence"]), model, millis, tuple(missing))


def join_symbols(predictions: list[str], spaces: list[bool]) -> str:
    """Join symbol predictions into one line, inserting spaces at word gaps."""
    parts = []
    for prediction, space in zip(predictions, spaces):
        if space and parts:
            parts.append(" ")
        parts.append(prediction)
    return "".join(parts)


def to_latex(line: str) -> str:
    """Convert a decoded line such as ``7×8=56`` to LaTeX (``7 \\times 8 = 56``)."""
    tokens = []
    for char in line:
        if char.isspace():
            tokens.append(r"\;")
        else:
            tokens.append(_LATEX.get(_EQUIVALENT.get(char, char), char))
    return " ".join(tokens)


def normalize_symbol(symbol: str) -> str:
    """Map equivalent ways of writing a symbol to one form."""
    symbol = symbol.strip()
    return _EQUIVALENT.get(symbol, symbol)


def same_symbol(intended: str, prediction: str) -> bool:
    """Compare what the writer intended with the prediction.

    Letters are compared without case: EMNIST "balanced" merges upper and
    lower case for letters that look the same (c/C, o/O, s/S, …).
    """
    a, b = normalize_symbol(intended), normalize_symbol(prediction)
    return a == b or a.casefold() == b.casefold()


@dataclass
class Verdict:
    level: str  # "clear", "readable" or "confused"
    headline: str
    tip: str


def legibility_verdict(intended: str, reading: Reading) -> Verdict:
    """Judge whether a handwritten symbol is readable, for the handwriting check."""
    intended = normalize_symbol(intended)
    shown = reading.prediction
    if same_symbol(intended, shown):
        if reading.confidence >= CLEAR_CONFIDENCE:
            return Verdict("clear", f"Crystal clear — read as “{shown}”.", "Anyone could read this one.")
        return Verdict(
            "readable",
            f"Readable, but the model hesitated ({reading.confidence:.0%}).",
            "Write it a little larger, with darker, unbroken strokes.",
        )
    tip = _LOOKALIKE_TIPS.get(frozenset({intended, normalize_symbol(shown)}))
    if tip is None:
        tip = _LOOKALIKE_TIPS.get(frozenset({intended.upper(), normalize_symbol(shown).upper()}))
    return Verdict(
        "confused",
        f"You meant “{intended}”, but it reads as “{shown}”.",
        tip or "Close open loops, avoid stray marks, and keep the symbol centred in the photo.",
    )


__all__ = [
    "CLEAR_CONFIDENCE",
    "LOW_CONFIDENCE",
    "MODES",
    "Reading",
    "Verdict",
    "display_label",
    "join_symbols",
    "legibility_verdict",
    "normalize_symbol",
    "read_symbol",
    "same_symbol",
    "to_latex",
]
