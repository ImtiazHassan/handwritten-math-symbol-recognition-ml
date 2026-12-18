"""Whole-system test: sample file → crop → split → real pipeline → recognizers.

Only the trained weights are replaced (by a stand-in model that records what
it receives). Loading, cropping, segmentation, ``run_pipeline``,
``preprocess_image`` and both recognizer modules are the real code, so this
test catches interface mismatches between the modules.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from support.document_input import crop_fraction, load_document
from support.note_decoder import join_symbols, read_symbol
from support.segmentation import segment_line

SAMPLES = Path(__file__).resolve().parent.parent / "examples" / "samples"


class RecordingModel:
    """Answers with fixed probabilities and keeps every input it sees."""

    def __init__(self, probabilities):
        self.probabilities = np.asarray([probabilities], dtype=np.float32)
        self.inputs = []

    def predict(self, batch, verbose=0):
        self.inputs.append(np.asarray(batch))
        return self.probabilities


@pytest.fixture
def models(monkeypatch, tmp_path):
    text_model = RecordingModel([0.1, 0.9])
    math_model = RecordingModel([0.7, 0.1, 0.1, 0.05, 0.05])
    labels = tmp_path / "math_labels.json"
    labels.write_text(json.dumps(["+", "-", "×", "÷", "="]), encoding="utf-8")

    monkeypatch.setattr("support.recognizer.load_character_model", lambda: text_model)
    monkeypatch.setattr("support.recognizer._load_labels", lambda: ["0", "A"])
    monkeypatch.setattr("support.math_recognizer.load_math_model", lambda: math_model)
    monkeypatch.setattr("support.math_recognizer._LABELS_PATH", labels)
    return text_model, math_model


def check_model_input(batch: np.ndarray) -> None:
    """Every model must receive the agreed format: 28×28, float32, 0–1, white ink on black."""
    assert batch.shape == (1, 28, 28, 1)
    assert batch.dtype == np.float32
    assert 0.0 <= batch.min() and batch.max() <= 1.0
    image = batch[0, :, :, 0]
    assert image[0, 0] == 0.0  # black background in the corner
    assert image.max() > 0.5  # bright ink somewhere


@pytest.mark.parametrize("mode", ["text", "math", "mixed"])
def test_decode_sample_line_through_real_pipeline(models, mode):
    page = load_document((SAMPLES / "teacher_notes.pdf").read_bytes(), "teacher_notes.pdf")[0]
    line = crop_fraction(page, 0.11, 0.33, 0.94, 0.47)  # "x + 5 = 10"
    symbols = segment_line(line).symbols
    assert len(symbols) == 6

    readings = [read_symbol(symbol.image, mode) for symbol in symbols]
    expected = {"text": "A", "math": "+", "mixed": "A"}[mode]  # mixed: text model is sure (0.9)
    assert {reading.prediction for reading in readings} == {expected}
    assert join_symbols([r.prediction for r in readings], [s.space_before for s in symbols]).count(" ") == 4

    text_model, math_model = models
    used = [math_model] if mode == "math" else [text_model]  # mixed never needs the math model here
    for model in used:
        assert len(model.inputs) == 6
        for batch in model.inputs:
            check_model_input(batch)


def test_chalkboard_photo_reaches_models_in_the_same_format(models):
    photo = load_document((SAMPLES / "board_photo.jpg").read_bytes(), "board_photo.jpg")[0]
    segmentation = segment_line(photo)
    assert segmentation.light_on_dark
    reading = read_symbol(segmentation.symbols[0].image, "text")
    assert reading.prediction == "A"
    check_model_input(models[0].inputs[0])


def test_text_recognizer_accepts_processed_arrays(models):
    """run_pipeline hands recognize_text an already processed array."""
    from support.text_recognizer import recognize_text

    processed = np.zeros((28, 28, 1), dtype=np.float32)
    processed[10:18, 12:16] = 1.0
    assert recognize_text(processed) == {"text": "A", "confidence": pytest.approx(0.9)}
    assert np.array_equal(models[0].inputs[0][0], processed)
