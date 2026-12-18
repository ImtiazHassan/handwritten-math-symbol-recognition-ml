"""Turn uploaded files (photos, scans, PDFs) into page images for the app.

Owner: Muntaha. The app accepts a photo of a board, a scanned page or a PDF of
class notes. This module only *loads* the file and lets the user pick a region;
it does not preprocess for the models (that is ``support/preprocessing.py``).
"""

from __future__ import annotations

from io import BytesIO

from PIL import Image, ImageDraw, ImageOps, UnidentifiedImageError

IMAGE_TYPES = ("png", "jpg", "jpeg", "bmp", "webp")
SUPPORTED_TYPES = IMAGE_TYPES + ("pdf",)
MAX_UPLOAD_MB = 15
MAX_PDF_PAGES = 30
MIN_SIDE_PX = 8
MAX_SIDE_PX = 8000
# 2.0 renders a PDF page at 144 dpi: sharp enough for handwriting, still fast.
PDF_RENDER_SCALE = 2.0


class DocumentError(ValueError):
    """Raised when an uploaded file cannot be used. The message is shown to the user."""


def file_extension(filename: str) -> str:
    """Return the lower-case extension of ``filename`` without the dot."""
    if "." not in filename:
        return ""
    return filename.rsplit(".", 1)[-1].lower()


def load_document(data: bytes, filename: str, max_pages: int = MAX_PDF_PAGES) -> list[Image.Image]:
    """Load an uploaded file and return its pages as RGB images.

    A photo or scan gives one page. A PDF gives one image per page, up to
    ``max_pages``. Raises ``DocumentError`` with a readable message for empty,
    oversized, unsupported or damaged files.
    """
    if not data:
        raise DocumentError("The uploaded file is empty.")
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise DocumentError(f"The file is larger than {MAX_UPLOAD_MB} MB. Please upload a smaller file.")

    extension = file_extension(filename)
    if extension not in SUPPORTED_TYPES:
        allowed = ", ".join(t.upper() for t in SUPPORTED_TYPES)
        raise DocumentError(f"Unsupported file type '.{extension}'. Use one of: {allowed}.")

    pages = render_pdf_pages(data, max_pages=max_pages) if extension == "pdf" else [_open_image(data)]
    for number, page in enumerate(pages, start=1):
        _check_size(page, number if len(pages) > 1 else None)
    return pages


def _open_image(data: bytes) -> Image.Image:
    try:
        with Image.open(BytesIO(data)) as probe:
            probe.verify()
        image = Image.open(BytesIO(data))
        # Phone photos store their rotation in EXIF; apply it so text is upright.
        image = ImageOps.exif_transpose(image)
        return _flatten_to_rgb(image)
    except (UnidentifiedImageError, OSError, SyntaxError) as exc:
        raise DocumentError("The file could not be read as an image. It may be damaged.") from exc


def _flatten_to_rgb(image: Image.Image) -> Image.Image:
    """Convert to RGB, placing transparent areas on white paper."""
    if image.mode in ("RGBA", "LA") or (image.mode == "P" and "transparency" in image.info):
        rgba = image.convert("RGBA")
        paper = Image.new("RGB", rgba.size, (255, 255, 255))
        paper.paste(rgba, mask=rgba.getchannel("A"))
        return paper
    return image.convert("RGB")


def _check_size(image: Image.Image, page: int | None) -> None:
    where = f"Page {page} is" if page else "The image is"
    width, height = image.size
    if width < MIN_SIDE_PX or height < MIN_SIDE_PX:
        raise DocumentError(f"{where} too small ({width}×{height} px). Use at least {MIN_SIDE_PX}×{MIN_SIDE_PX} px.")
    if width > MAX_SIDE_PX or height > MAX_SIDE_PX:
        raise DocumentError(f"{where} too large ({width}×{height} px). Keep each side under {MAX_SIDE_PX} px.")


def render_pdf_pages(data: bytes, scale: float = PDF_RENDER_SCALE, max_pages: int = MAX_PDF_PAGES) -> list[Image.Image]:
    """Render the pages of a PDF to RGB images with pdfium."""
    try:
        import pypdfium2 as pdfium
    except ImportError as exc:  # pragma: no cover - listed in requirements.txt
        raise DocumentError("PDF support needs the 'pypdfium2' package: pip install pypdfium2") from exc

    try:
        pdf = pdfium.PdfDocument(data)
    except pdfium.PdfiumError as exc:
        raise DocumentError("The PDF could not be opened. It may be damaged or password-protected.") from exc

    try:
        if len(pdf) == 0:
            raise DocumentError("The PDF has no pages.")
        pages = []
        for index in range(min(len(pdf), max_pages)):
            page = pdf[index]
            try:
                pages.append(page.render(scale=scale).to_pil().convert("RGB"))
            finally:
                page.close()
        return pages
    finally:
        pdf.close()


def crop_fraction(image: Image.Image, left: float, top: float, right: float, bottom: float) -> Image.Image:
    """Crop ``image`` to a box given as fractions (0–1) of its width and height."""
    box = fraction_box(image.size, left, top, right, bottom)
    return image.crop(box)


def fraction_box(size: tuple[int, int], left: float, top: float, right: float, bottom: float) -> tuple[int, int, int, int]:
    """Convert a fractional box to pixel coordinates, keeping at least 1 px."""
    if not (0.0 <= left < right <= 1.0 and 0.0 <= top < bottom <= 1.0):
        raise ValueError("crop box must satisfy 0 <= left < right <= 1 and 0 <= top < bottom <= 1")
    width, height = size
    x0, y0 = int(round(left * width)), int(round(top * height))
    x1, y1 = int(round(right * width)), int(round(bottom * height))
    return x0, y0, max(x1, x0 + 1), max(y1, y0 + 1)


def draw_crop_box(image: Image.Image, left: float, top: float, right: float, bottom: float) -> Image.Image:
    """Return a copy of ``image`` with the selected region outlined and the rest dimmed."""
    box = fraction_box(image.size, left, top, right, bottom)
    preview = image.convert("RGB")
    shade = Image.new("RGB", preview.size, (20, 30, 50))
    dimmed = Image.blend(preview, shade, 0.45)
    dimmed.paste(preview.crop(box), box[:2])
    outline = max(2, min(preview.size) // 150)
    ImageDraw.Draw(dimmed).rectangle(box, outline=(230, 57, 70), width=outline)
    return dimmed


__all__ = [
    "DocumentError",
    "IMAGE_TYPES",
    "MAX_UPLOAD_MB",
    "SUPPORTED_TYPES",
    "crop_fraction",
    "draw_crop_box",
    "file_extension",
    "fraction_box",
    "load_document",
    "render_pdf_pages",
]
