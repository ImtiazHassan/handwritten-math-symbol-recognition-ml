"""Tests for reading symbols through the pipeline and building the decoded line."""

import pytest

from support.note_decoder import (
    Reading,
    display_label,
    join_symbols,
    legibility_verdict,
    normalize_symbol,
    read_symbol,
    same_symbol,
    to_latex,
)


def fake_recognizer(answers: dict):
    """Return a stand-in for run_pipeline that answers per mode."""

    def recognize(image, mode):
        answer = answers[mode]
        if isinstance(answer, Exception):
            raise answer
        return answer

    return recognize


def test_text_mode_uses_text_model():
    reading = read_symbol(object(), "text", fake_recognizer({"text": {"text": "A", "confidence": 0.9}}))
    assert (reading.prediction, reading.model) == ("A", "text")
    assert reading.confidence == pytest.approx(0.9)
    assert reading.millis >= 0


def test_math_mode_reads_label_key():
    reading = read_symbol(object(), "math", fake_recognizer({"math": {"label": "÷", "confidence": 0.7}}))
    assert reading.prediction == "÷"


def test_mixed_mode_asks_math_model_when_text_model_is_unsure():
    recognize = fake_recognizer({
        "text": {"text": "Z", "confidence": 0.41},
        "math": {"label": "=", "confidence": 0.93},
    })
    reading = read_symbol(object(), "mixed", recognize)
    assert (reading.prediction, reading.model) == ("=", "math")


def test_mixed_mode_trusts_a_sure_text_model():
    # The math model is close to 100 % sure about anything; that must not win.
    calls = []

    def recognize(image, mode):
        calls.append(mode)
        return {"text": "8", "confidence": 0.89} if mode == "text" else {"label": "=", "confidence": 1.0}

    reading = read_symbol(object(), "mixed", recognize)
    assert (reading.prediction, reading.model) == ("8", "text")
    assert calls == ["text"]  # the math model was not even asked


def test_mixed_mode_falls_back_when_one_model_is_missing():
    recognize = fake_recognizer({
        "text": {"text": "7", "confidence": 0.5},
        "math": FileNotFoundError("math symbol model is unavailable"),
    })
    reading = read_symbol(object(), "mixed", recognize)
    assert reading.prediction == "7"
    assert reading.missing == ("math",)


def test_missing_model_error_reaches_the_app():
    recognize = fake_recognizer({"text": FileNotFoundError("character model is unavailable")})
    with pytest.raises(FileNotFoundError, match="character model"):
        read_symbol(object(), "text", recognize)


def test_unknown_mode_is_rejected():
    with pytest.raises(ValueError):
        read_symbol(object(), "cursive", fake_recognizer({}))


def test_default_recognizer_is_run_pipeline(monkeypatch):
    calls = []
    monkeypatch.setattr(
        "support.note_decoder.run_pipeline",
        lambda image, mode: calls.append(mode) or {"text": "B", "confidence": 0.5},
    )
    assert read_symbol(object(), "text").prediction == "B"
    assert calls == ["text"]


def test_math_checkpoint_label_names_are_shown_as_symbols():
    assert display_label("\\alpha") == "α"
    assert display_label("\\sqrt") == "√"
    assert display_label("COMMA") == ","
    assert display_label("x") == "x"
    reading = read_symbol(object(), "math", fake_recognizer({"math": {"label": "\\pi", "confidence": 0.8}}))
    assert reading.prediction == "π"
    assert to_latex("2π") == r"2 \pi"


def test_low_confidence_flag():
    assert Reading("A", 0.3, "text", 1.0).is_low
    assert not Reading("A", 0.9, "text", 1.0).is_low


def test_join_symbols_inserts_word_spaces():
    assert join_symbols(list("CSE445"), [False, False, False, True, False, False]) == "CSE 445"
    assert join_symbols(["a"], [True]) == "a"  # never starts with a space


def test_to_latex_converts_math_symbols():
    assert to_latex("7×8=56") == r"7 \times 8 = 5 6"
    assert to_latex("12÷4") == r"1 2 \div 4"
    assert r"\;" in to_latex("x + 5")
    assert to_latex("50%") == r"5 0 \%"


def test_symbol_equivalents():
    assert normalize_symbol(" − ") == "-"
    assert normalize_symbol("*") == "×"
    assert same_symbol("c", "C")
    assert same_symbol("/", "÷")
    assert not same_symbol("1", "7")


def test_verdict_levels():
    assert legibility_verdict("A", Reading("A", 0.95, "text", 1.0)).level == "clear"
    assert legibility_verdict("A", Reading("a", 0.65, "text", 1.0)).level == "readable"
    confused = legibility_verdict("1", Reading("I", 0.8, "text", 1.0))
    assert confused.level == "confused"
    assert "flag" in confused.tip


def test_verdict_has_general_tip_for_unknown_pair():
    verdict = legibility_verdict("K", Reading("R", 0.6, "text", 1.0))
    assert verdict.level == "confused" and verdict.tip
