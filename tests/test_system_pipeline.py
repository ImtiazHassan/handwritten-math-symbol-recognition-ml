"""Whole-system test: sample file → crop → split → real pipeline → recognizers.

Only the trained weights are replaced (by stand-ins that record what they
receive). Loading, cropping, segmentation, ``run_pipeline``,
``preprocess_image`` and the recognizer modules are the real code, so this
test catches interface mismatches between the modules.
"""

from pathlib import Path

import numpy as np
import pytest
import torch

from support.document_input import crop_fraction, load_document
from support.note_decoder import join_symbols, read_symbol
from support.segmentation import segment_line
SAMPLES = Path(__file__).resolve().parent.parent / "examples" / "samples"


class RecordingTextModel(torch.nn.Module):
    """Stands in for the EMNIST CNN: fixed logits (sure of "A"), records every input batch."""

    def __init__(self):
        super().__init__()
        self.inputs = []

    def forward(self, batch):
        self.inputs.append(batch.detach().numpy().copy())
        return torch.tensor([[6.0, 1.0, 0.5, 0.2]])


class RecordingMathModel(torch.nn.Module):
    """Stands in for the math CNN: fixed logits, records every input batch."""

    def __init__(self):
        super().__init__()
        self.inputs = []

    def forward(self, batch):
        self.inputs.append(batch.detach().numpy().copy())
        return torch.tensor([[4.0, 1.0, 0.5, 0.2]])


@pytest.fixture
def models(monkeypatch):
    text = RecordingTextModel()
    math = RecordingMathModel()
    monkeypatch.setattr("support.text_recognizer._load_model", lambda: (text, ("A", "B", "C", "D")))
    monkeypatch.setattr("support.math_recognizer._load_model", lambda: (math, ("+", "-", "=", "x")))
    return text, math


def check_model_input(array: np.ndarray) -> None:
    """Every model must receive the agreed format: 28×28, float32, 0–1, white ink on black."""
    image = np.squeeze(array)
    assert image.shape == (28, 28)
    assert image.dtype == np.float32
    assert 0.0 <= image.min() and image.max() <= 1.0
    assert image[0, 0] == 0.0  # black background in the corner
    assert image.max() > 0.5  # bright ink somewhere


@pytest.mark.parametrize("mode", ["text", "math", "mixed"])
def test_decode_sample_line_through_real_pipeline(models, mode):
    page = load_document((SAMPLES / "teacher_notes.pdf").read_bytes(), "teacher_notes.pdf")[0]
    line = crop_fraction(page, 0.11, 0.33, 0.94, 0.47)  # "x + 5 = 10"
    symbols = segment_line(line).symbols
    assert len(symbols) == 6

    readings = [read_symbol(symbol.image, mode) for symbol in symbols]
    expected = {"text": "A", "math": "+", "mixed": "A"}[mode]  # mixed: text answer is sure (0.9)
    assert {reading.prediction for reading in readings} == {expected}
    assert join_symbols([r.prediction for r in readings], [s.space_before for s in symbols]).count(" ") == 4

    text, math = models
    used = math if mode == "math" else text  # mixed never needs the math model here
    assert len(used.inputs) == 6
    for array in used.inputs:
        check_model_input(array)


def test_chalkboard_photo_reaches_models_in_the_same_format(models):
    photo = load_document((SAMPLES / "board_photo.jpg").read_bytes(), "board_photo.jpg")[0]
    segmentation = segment_line(photo)
    assert segmentation.light_on_dark
    assert read_symbol(segmentation.symbols[0].image, "math").prediction == "+"
    check_model_input(models[1].inputs[0])


class RecordingKerasModel:
    def __init__(self):
        self.inputs = []

    def predict(self, batch, verbose=0):
        self.inputs.append(np.asarray(batch))
        return np.array([[0.1, 0.9]], dtype=np.float32)


def test_emnist_recognizer_accepts_processed_arrays(monkeypatch, tmp_path):
    """support/recognizer.py (EMNIST CNN) must not preprocess an already processed array again."""
    from support.recognizer import predict_character

    model = RecordingKerasModel()
    monkeypatch.setattr("support.recognizer.load_character_model", lambda: model)
    monkeypatch.setattr("support.recognizer._load_labels", lambda: ["0", "A"])

    processed = np.zeros((28, 28), dtype=np.float32)
    processed[10:18, 12:16] = 1.0
    assert predict_character(processed) == {"prediction": "A", "confidence": pytest.approx(0.9)}
    assert np.array_equal(model.inputs[0][0, :, :, 0], processed)

