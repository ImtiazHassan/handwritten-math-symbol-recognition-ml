"""Tests for loading uploaded photos, scans and PDFs."""

from io import BytesIO

import pytest
from PIL import Image

from support.document_input import (
    DocumentError,
    crop_fraction,
    draw_crop_box,
    file_extension,
    fraction_box,
    load_document,
)


def image_bytes(image: Image.Image, fmt: str = "PNG") -> bytes:
    buffer = BytesIO()
    image.save(buffer, format=fmt)
    return buffer.getvalue()


def pdf_bytes(pages: int) -> bytes:
    images = [Image.new("RGB", (200, 280), (255, 255, 255)) for _ in range(pages)]
    buffer = BytesIO()
    images[0].save(buffer, format="PDF", save_all=True, append_images=images[1:])
    return buffer.getvalue()


def test_file_extension_is_lower_case():
    assert file_extension("Notes.PDF") == "pdf"
    assert file_extension("photo.final.JPG") == "jpg"
    assert file_extension("no_extension") == ""


def test_png_gives_one_rgb_page():
    pages = load_document(image_bytes(Image.new("L", (60, 40), 200)), "scan.png")
    assert len(pages) == 1
    assert pages[0].mode == "RGB"
    assert pages[0].size == (60, 40)


def test_transparent_png_is_placed_on_white_paper():
    image = Image.new("RGBA", (20, 20), (0, 0, 0, 0))
    page = load_document(image_bytes(image), "drawing.png")[0]
    assert page.getpixel((5, 5)) == (255, 255, 255)


def test_jpeg_is_supported():
    pages = load_document(image_bytes(Image.new("RGB", (32, 32), "white"), "JPEG"), "board.jpeg")
    assert pages[0].size == (32, 32)


def test_pdf_gives_one_image_per_page():
    pages = load_document(pdf_bytes(3), "notes.pdf")
    assert len(pages) == 3
    assert all(page.mode == "RGB" for page in pages)


def test_pdf_page_limit():
    assert len(load_document(pdf_bytes(3), "notes.pdf", max_pages=2)) == 2


@pytest.mark.parametrize(
    ("data", "name", "message"),
    [
        (b"", "empty.png", "empty"),
        (b"hello", "notes.docx", "Unsupported"),
        (b"not really an image", "broken.png", "could not be read"),
        (b"%PDF-1.4 broken", "broken.pdf", "could not be opened"),
    ],
)
def test_bad_files_give_readable_errors(data, name, message):
    with pytest.raises(DocumentError, match=message):
        load_document(data, name)


def test_tiny_image_is_rejected():
    with pytest.raises(DocumentError, match="too small"):
        load_document(image_bytes(Image.new("RGB", (4, 4))), "tiny.png")


def test_oversized_upload_is_rejected(monkeypatch):
    monkeypatch.setattr("support.document_input.MAX_UPLOAD_MB", 0)
    with pytest.raises(DocumentError, match="larger than"):
        load_document(image_bytes(Image.new("RGB", (20, 20))), "big.png")


def test_crop_fraction_returns_selected_region():
    image = Image.new("RGB", (200, 100))
    assert crop_fraction(image, 0.25, 0.1, 0.75, 0.6).size == (100, 50)


def test_fraction_box_keeps_at_least_one_pixel():
    assert fraction_box((10, 10), 0.0, 0.0, 0.01, 0.01) == (0, 0, 1, 1)


def test_fraction_box_rejects_inverted_box():
    with pytest.raises(ValueError):
        fraction_box((100, 100), 0.6, 0.0, 0.4, 1.0)


def test_crop_preview_keeps_size_and_dims_outside():
    image = Image.new("RGB", (100, 100), (255, 255, 255))
    preview = draw_crop_box(image, 0.4, 0.4, 0.6, 0.6)
    assert preview.size == image.size
    assert preview.getpixel((50, 50)) == (255, 255, 255)  # inside stays bright
    assert sum(preview.getpixel((5, 5))) < 3 * 255  # outside is dimmed
