from io import BytesIO

import numpy as np
from PIL import Image, ImageDraw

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
    assert app.DEMO_IMAGE_PATH.is_file()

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


def test_backend_adapters_are_importable() -> None:
    backends = app.get_backends()
    assert callable(backends["preprocess"])
    assert callable(backends["text"])
    assert callable(backends["math"])
