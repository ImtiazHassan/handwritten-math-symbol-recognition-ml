from io import BytesIO
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image, ImageDraw
import pytest
from streamlit.testing.v1 import AppTest

import app


class UploadedImage:
    def __init__(self, name: str, data: bytes) -> None:
        self.name = name
        self.size = len(data)
        self._stream = BytesIO(data)

    def seek(self, offset: int) -> None:
        self._stream.seek(offset)

    def read(self, size: int = -1) -> bytes:
        return self._stream.read(size)

    def tell(self) -> int:
        return self._stream.tell()


def make_upload(name: str = "symbol.png") -> UploadedImage:
    image = Image.new("L", (96, 96), color=255)
    draw = ImageDraw.Draw(image)
    draw.ellipse((24, 18, 72, 78), fill=0)
    stream = BytesIO()
    image.save(stream, format="PNG")
    return UploadedImage(name, stream.getvalue())


def test_upload_validation_accepts_png() -> None:
    valid, message = app.validate_upload(make_upload())
    assert valid
    assert message == ""


def test_upload_validation_rejects_extension() -> None:
    valid, message = app.validate_upload(make_upload("symbol.txt"))
    assert not valid
    assert "Unsupported" in message


def test_upload_validation_rejects_corrupt_image() -> None:
    uploaded = UploadedImage("broken.png", b"not an image")

    valid, message = app.validate_upload(uploaded)

    assert not valid
    assert "not a valid image" in message


def test_upload_validation_rejects_file_over_size_limit() -> None:
    uploaded = make_upload()
    uploaded.size = app.MAX_FILE_SIZE_MB * 1024 * 1024 + 1

    valid, message = app.validate_upload(uploaded)

    assert not valid
    assert "larger than 10 MB" in message


def test_local_preprocess_returns_white_ink_on_black_float_array() -> None:
    image = Image.new("L", (96, 96), color=255)
    draw = ImageDraw.Draw(image)
    draw.ellipse((24, 18, 72, 78), fill=0)

    grayscale, threshold, processed = app.local_preprocess(image, 28)

    assert grayscale.shape == (96, 96)
    assert threshold.shape == (96, 96)
    assert processed.shape == (28, 28)
    assert processed.dtype == np.float32
    assert 0.0 <= float(processed.min()) <= float(processed.max()) <= 1.0
    assert processed.max() > 0.0


def test_bundled_math_sample_is_available_and_preprocessable() -> None:
    if not app.DEMO_IMAGE_PATH.is_file():
        pytest.skip("OffHME sample is generated locally and is not committed")

    with Image.open(app.DEMO_IMAGE_PATH) as sample:
        _, _, processed = app.local_preprocess(sample, 28)

    assert processed.shape == (28, 28)
    assert processed.max() > 0.0


def test_normalize_result_supports_prediction_and_label_keys() -> None:
    prediction = app.normalize_result(
        {"prediction": "A", "confidence": 95},
        "text",
    )
    label = app.normalize_result(
        {"label": "+", "confidence": 0.91},
        "math",
    )

    assert prediction["prediction"] == "A"
    assert prediction["confidence"] == 0.95
    assert label["prediction"] == "+"
    assert label["confidence"] == 0.91


def test_score_label_is_model_confidence_for_both_trained_models() -> None:
    assert app.score_label("text") == "Model confidence"
    assert app.score_label("math") == "Model confidence"


def test_score_label_uses_model_confidence_with_trained_text_model(monkeypatch) -> None:
    monkeypatch.setattr(app, "trained_text_model", lambda: True)
    assert app.score_label("text") == "Model confidence"


def test_copy_result_html_escapes_prediction_content() -> None:
    markup = app.copy_result_button_html('</button><script>alert("x")</script>')

    assert "Copy result" in markup
    assert "<script>" not in markup
    assert "&lt;script&gt;" in markup


def test_backend_adapters_are_importable() -> None:
    backends = app.get_backends()
    assert callable(backends["pipeline"])
    assert callable(backends["preprocess"])
    assert callable(backends["text"])
    assert callable(backends["math"])


def test_math_model_status_reports_missing_checkpoint(monkeypatch, tmp_path) -> None:
    checkpoint = tmp_path / "math_symbol_cnn.pt"
    monkeypatch.setattr(
        app,
        "optional_import",
        lambda module_name: SimpleNamespace(
            recognize_math=lambda image: image,
            MODEL_PATH=checkpoint,
        )
        if module_name == "support.math_recognizer"
        else None,
    )

    assert app.math_model_status() == ("Model file missing", "is-unavailable")


def test_math_model_status_reports_available_checkpoint(monkeypatch, tmp_path) -> None:
    checkpoint = tmp_path / "math_symbol_cnn.pt"
    checkpoint.touch()
    monkeypatch.setattr(
        app,
        "optional_import",
        lambda module_name: SimpleNamespace(
            recognize_math=lambda image: image,
            MODEL_PATH=checkpoint,
        )
        if module_name == "support.math_recognizer"
        else None,
    )

    assert app.math_model_status() == ("Checkpoint present", "is-ready")


def test_streamlit_ui_renders_and_navigates_without_server() -> None:
    app_test = AppTest.from_file(str(app.ROOT / "app.py"), default_timeout=20).run()

    assert not app_test.exception
    assert "Recognize Handwriting" in [button.label for button in app_test.button]
    assert any("Recognition studio" in block.value for block in app_test.markdown)
    assert not any("NSU · CSE445" in block.value for block in app_test.markdown)

    app_test.radio[1].set_value("math").run()
    assert not app_test.exception

    app_test.radio[0].set_value("How to use").run()
    instruction_cards = [
        block.value
        for block in app_test.markdown
        if "class=\"instruction-card\"" in block.value
    ]
    assert len(instruction_cards) == 4
    assert any("Add a photo" in card for card in instruction_cards)
    assert any("Use English Sentence, Text, or Math." in card for card in instruction_cards)

    app_test.radio[0].set_value("About").run()
    assert not app_test.exception
    about_content = "\n".join(block.value for block in app_test.markdown)
    assert "Handwritten digits" in about_content
    assert "RECOGNITION FLOW" in about_content
    assert "Three recognition modes" in about_content
    assert "Sentence mode reads one line; multi-line pages and equations are not supported." in about_content
    assert not any(
        detail in about_content
        for detail in (
            "Technology",
            "Course",
            "Team",
            "CSE445",
            "North South University",
            "Shidratul Muntaha",
            "2312328042",
            "Mohammad Imtiaz Hassan",
            "2321196642",
            "Tamanna Islam Sonali",
            "2312735042",
            "Ahnaf Akib Ahmed",
            "2312304642",
        )
    )


def test_streamlit_ui_uploads_and_recognizes_text(monkeypatch) -> None:
    class FakeTextModel(torch.nn.Module):
        def forward(self, batch):
            return torch.tensor([[5.0, 0.0]])

    monkeypatch.setattr("support.text_recognizer._load_model", lambda: (FakeTextModel(), ("7", "A")))
    app_test = AppTest.from_file(str(app.ROOT / "app.py"), default_timeout=20).run()
    recognize_button = next(
        button for button in app_test.button if button.label == "Recognize Handwriting"
    )
    assert recognize_button.disabled

    upload = make_upload()
    upload.seek(0)
    app_test.file_uploader[0].set_value(
        (upload.name, upload.read(), "image/png")
    ).run()
    assert not app_test.exception
    recognize_button = next(
        button for button in app_test.button if button.label == "Recognize Handwriting"
    )
    assert not recognize_button.disabled

    recognize_button.click().run()

    assert not app_test.exception
    assert any(
        "Recognized character" in block.value and "Model confidence" in block.value
        for block in app_test.markdown
    )

    next(
        button for button in app_test.button if button.label == "Clear result"
    ).click().run()
    assert not app_test.exception
    assert any("Your result will appear here" in block.value for block in app_test.markdown)

    next(
        button for button in app_test.button if button.label == "Upload another image"
    ).click().run()
    assert not app_test.exception
    recognize_button = next(
        button for button in app_test.button if button.label == "Recognize Handwriting"
    )
    assert recognize_button.disabled


def test_recognize_routes_original_image_and_mode_through_pipeline(monkeypatch) -> None:
    image = Image.new("RGB", (96, 96))
    expected_processed = np.ones((28, 28), dtype=np.float32)
    calls = []

    def run_pipeline(input_image, mode):
        calls.append((input_image, mode))
        return {"label": "+", "confidence": 0.75}

    monkeypatch.setattr(app, "run_backend_preprocess", lambda *_: (
        np.zeros((96, 96), dtype=np.uint8),
        np.zeros((96, 96), dtype=np.uint8),
        expected_processed,
    ))
    monkeypatch.setattr(app, "get_backends", lambda: {"pipeline": run_pipeline})

    result, threshold, processed = app.recognize(image, "math")

    assert result == {"prediction": "+", "confidence": 0.75, "mode": "math"}
    assert calls == [(image, "math")]
    assert threshold.shape == (96, 96)
    assert processed is expected_processed


def test_recognize_sentence_uses_full_line_without_character_preprocessing(monkeypatch) -> None:
    image = Image.new("RGB", (240, 80), "white")
    seen = []

    def fake_sentence(image_arg):
        seen.append(image_arg.size)
        return "A handwritten sentence."

    monkeypatch.setattr("support.sentence_recognizer.recognize_sentence", fake_sentence)
    monkeypatch.setattr(app, "run_backend_preprocess", lambda *_: pytest.fail("single-character preprocessing is not used"))

    result, threshold, grayscale = app.recognize(image, "sentence")

    assert result == {"prediction": "A handwritten sentence.", "confidence": None, "mode": "sentence"}
    assert seen == [(240, 80)]
    assert threshold.shape == grayscale.shape == (80, 240)


def test_streamlit_ui_recognizes_uploaded_sentence(monkeypatch) -> None:
    monkeypatch.setattr("support.sentence_recognizer.recognize_sentence", lambda _image: "This is a sentence.")
    for entrypoint in ("app.py", "main.py"):
        app_test = AppTest.from_file(str(app.ROOT / entrypoint), default_timeout=20).run()
        mode = next(radio for radio in app_test.radio if radio.label == "Recognition mode")
        mode.set_value("sentence").run()

        upload = make_upload("sentence.png")
        upload.seek(0)
        app_test.file_uploader[0].set_value((upload.name, upload.read(), "image/png")).run()
        next(button for button in app_test.button if button.label == "Recognize Handwriting").click().run()

        assert not app_test.exception
        assert any("This is a sentence." in area.value for area in app_test.text_area)
        assert any(button.label == "Download transcription" for button in app_test.download_button)


def test_recognize_translates_missing_pipeline_model(monkeypatch) -> None:
    monkeypatch.setattr(
        app,
        "run_backend_preprocess",
        lambda *_: (
            np.zeros((28, 28), dtype=np.uint8),
            np.zeros((28, 28), dtype=np.uint8),
            np.zeros((28, 28), dtype=np.float32),
        ),
    )

    def run_pipeline(_image, _mode):
        raise FileNotFoundError("missing checkpoint")

    monkeypatch.setattr(app, "get_backends", lambda: {"pipeline": run_pipeline})

    with pytest.raises(RuntimeError, match="recognition model is missing"):
        app.recognize(Image.new("RGB", (28, 28)), "math")
