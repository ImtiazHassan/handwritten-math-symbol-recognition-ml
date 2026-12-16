"""Tests for mathematical symbol recognition."""

import csv
import json
import sys

import numpy as np
import pytest
import torch
from PIL import Image
from PIL import ImageDraw

from support import math_recognizer
from support.math_recognizer import recognize_math, INPUT_SIZE
from training import evaluate_math_samples
from training.evaluate_math_samples import (
    preprocess_symbol,
    summarize_metrics,
    validate_expected_labels,
)
from training.extract_offhme_symbols import normalized_crop, split_sources


@pytest.fixture
def stub_math_model(monkeypatch):
    class FixedLogitModel:
        def __call__(self, _image):
            return torch.tensor([[0.0, 2.0]], dtype=torch.float32)

    model = FixedLogitModel()
    monkeypatch.setattr(
        math_recognizer,
        "_load_model",
        lambda: (model, ("+", "=")),
    )
    return model


def test_valid_image(stub_math_model):
    image = np.zeros((INPUT_SIZE, INPUT_SIZE), dtype=np.float32)
    result = recognize_math(image)

    assert isinstance(result, dict)
    assert result["label"] == "="
    assert isinstance(result["confidence"], float)


def test_invalid_input():
    with pytest.raises(TypeError):
        recognize_math([[0, 1], [1, 0]])


def test_invalid_shape():
    image = np.zeros((10, 10), dtype=np.float32)

    with pytest.raises(ValueError):
        recognize_math(image)


def test_invalid_dtype():
    image = np.zeros((INPUT_SIZE, INPUT_SIZE), dtype=np.float64)

    with pytest.raises(TypeError, match="dtype float32"):
        recognize_math(image)


def test_non_finite_pixels():
    image = np.zeros((INPUT_SIZE, INPUT_SIZE), dtype=np.float32)
    image[0, 0] = np.nan

    with pytest.raises(ValueError, match="finite"):
        recognize_math(image)


@pytest.mark.parametrize("value", [-0.01, 1.01])
def test_pixels_out_of_range(value):
    image = np.zeros((INPUT_SIZE, INPUT_SIZE), dtype=np.float32)
    image[0, 0] = value

    with pytest.raises(ValueError, match="between 0.0 and 1.0"):
        recognize_math(image)


def test_prediction_has_supported_shape(stub_math_model):
    image = np.zeros((INPUT_SIZE, INPUT_SIZE), dtype=np.float32)
    result = recognize_math(image)

    assert set(result) == {"label", "confidence"}
    assert 0.0 <= result["confidence"] <= 1.0


def test_normalized_crop_is_28_by_28_with_white_background():
    source = Image.new("L", (100, 100), color=0)
    ImageDraw.Draw(source).rectangle((30, 40, 70, 60), fill=255)

    crop = normalized_crop(source, (30, 40, 70, 60))

    assert crop.mode == "L"
    assert crop.size == (28, 28)
    assert np.asarray(crop, dtype=np.uint8).min() == 0


def test_source_image_split_is_deterministic_and_disjoint():
    source_ids = [f"{index:05d}" for index in range(100)]

    first = split_sources(source_ids)
    second = split_sources(source_ids)

    assert first == second
    assert set(first.values()) == {"train", "val", "test"}
    assert len(set(first.values())) == 3


@pytest.mark.parametrize(("background", "ink"), [(255, 0), (0, 255)])
def test_external_symbol_preprocessing_normalizes_both_polarities(background, ink):
    source = Image.new("L", (100, 100), color=background)
    ImageDraw.Draw(source).ellipse((30, 25, 70, 75), fill=ink)

    crop = preprocess_symbol(source)

    assert crop.shape == (28, 28)
    assert crop.dtype == np.float32
    assert crop.min() == 0.0
    assert crop.max() == 1.0


def test_external_symbol_preprocessing_rejects_blank_image():
    source = Image.new("L", (100, 100), color=255)

    with pytest.raises(ValueError, match="no visible symbol ink"):
        preprocess_symbol(source)


def test_external_symbol_preprocessing_ignores_mild_paper_shadows():
    background = np.tile(np.linspace(200, 230, 100, dtype=np.uint8), (100, 1))
    source = Image.fromarray(background)
    ImageDraw.Draw(source).ellipse((35, 25, 65, 75), fill=15)

    crop = preprocess_symbol(source)

    assert crop.shape == (28, 28)
    assert np.count_nonzero(crop[:, 0]) == 0
    assert np.count_nonzero(crop[:, -1]) == 0


def test_external_evaluation_reports_per_class_metrics_and_confusion_matrix():
    report = summarize_metrics(
        expected=["+", "+", "=", "="],
        predicted=["+", "=", "+", "="],
    )

    assert report["accuracy"] == 0.5
    assert report["macro_f1"] == 0.5
    assert report["per_class"]["+"]["support"] == 2
    assert report["per_class"]["+"]["precision"] == 0.5
    assert report["confusion_matrix"] == {
        "labels": ["+", "="],
        "counts": [[1, 1], [1, 1]],
    }


def test_external_evaluation_metrics_handle_unpredicted_class():
    report = summarize_metrics(expected=["+", "+", "="], predicted=["+", "+", "+"])

    assert report["per_class"]["="]["predicted_count"] == 0
    assert report["per_class"]["="]["precision"] == 0.0
    assert report["per_class"]["="]["recall"] == 0.0
    assert report["per_class"]["="]["f1"] == 0.0


def test_external_evaluation_rejects_unsupported_expected_labels():
    with pytest.raises(ValueError, match=r"unsupported.*\\div"):
        validate_expected_labels(["+", r"\div"], ("+", "-", "="))


def test_external_evaluator_writes_report_from_manifest_relative_image(
    tmp_path, monkeypatch
):
    sample_path = tmp_path / "sample.png"
    sample = Image.new("L", (64, 64), color=255)
    ImageDraw.Draw(sample).ellipse((20, 12, 44, 52), fill=0)
    sample.save(sample_path)
    manifest_path = tmp_path / "samples.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as manifest_file:
        writer = csv.writer(manifest_file)
        writer.writerow(["crop", "label"])
        writer.writerow([sample_path.name, "+"])

    report_path = tmp_path / "report.json"
    monkeypatch.setattr(sys, "argv", [
        "evaluate_math_samples.py",
        "--manifest",
        str(manifest_path),
        "--output",
        str(report_path),
    ])
    monkeypatch.setattr(evaluate_math_samples, "supported_labels", lambda: ("+",))
    monkeypatch.setattr(
        evaluate_math_samples,
        "recognize_math",
        lambda _image: {"label": "+", "confidence": 0.9},
    )

    evaluate_math_samples.main()

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["sample_count"] == 1
    assert report["predictions"][0]["expected"] == "+"
    assert report["predictions"][0]["predicted"] == "+"
    assert "confusion_matrix" in report
