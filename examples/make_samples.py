"""Create the demo inputs used by the app's "Try a sample" option.

Owner: Muntaha.  Run:  python examples/make_samples.py

The samples are *synthetic*: each character is drawn separately in a
handwriting-style font (Ink Free / Segoe Print on Windows, any TrueType font
elsewhere) with random rotation, size and baseline jitter. They let anyone try
the app without their own photo. They are demo inputs only and are never used
to train or evaluate a model.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

OUT_DIR = Path(__file__).resolve().parent / "samples"
FONT_CANDIDATES = (
    "C:/Windows/Fonts/Inkfree.ttf",
    "C:/Windows/Fonts/segoepr.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
)
PEN_BLUE = (28, 45, 120)
PEN_BLACK = (25, 25, 30)
CHALK = (238, 238, 228)


def find_font() -> str:
    for candidate in FONT_CANDIDATES:
        if Path(candidate).is_file():
            return candidate
    raise SystemExit("No TrueType font found; edit FONT_CANDIDATES.")


def write_line(canvas: Image.Image, text: str, x: int, baseline: int, size: int, color, rng, stroke: int = 2) -> None:
    """Draw ``text`` one character at a time so it looks hand-placed."""
    font_path = find_font()
    for char in text:
        if char == " ":
            x += int(size * rng.uniform(0.45, 0.6))
            continue
        font = ImageFont.truetype(font_path, int(size * rng.uniform(0.92, 1.08)))
        box = font.getbbox(char, stroke_width=stroke)
        glyph = Image.new("RGBA", (box[2] + 2 * size // 4, box[3] + 2 * size // 4), (0, 0, 0, 0))
        ImageDraw.Draw(glyph).text(
            (size // 4, size // 4), char, font=font, fill=color + (255,), stroke_width=stroke, stroke_fill=color + (255,)
        )
        glyph = glyph.rotate(float(rng.uniform(-7, 7)), resample=Image.Resampling.BICUBIC, expand=True)
        tight = glyph.getbbox()
        if tight:
            glyph = glyph.crop(tight)
        y = baseline - glyph.height + int(rng.uniform(-0.05, 0.05) * size)
        if char in "+×÷=-":
            y = baseline - int(size * 0.42) - glyph.height // 2
        canvas.paste(glyph, (x, y), glyph)
        x += glyph.width + int(size * rng.uniform(0.18, 0.3))


def ruled_paper(width: int, height: int, spacing: int, margin: int | None = None) -> Image.Image:
    paper = Image.new("RGB", (width, height), (252, 251, 246))
    draw = ImageDraw.Draw(paper)
    for y in range(spacing, height, spacing):
        draw.line([(0, y), (width, y)], fill=(205, 218, 238), width=2)
    if margin:
        draw.line([(margin, 0), (margin, height)], fill=(236, 190, 194), width=2)
    return paper


def teacher_notes(rng) -> None:
    pages = []
    width, height = 1240, 1754  # A4 at 150 dpi
    page = ruled_paper(width, height, 88, margin=110)
    write_line(page, "Algebra - class 7", 150, 230, 62, PEN_BLACK, rng, stroke=1)
    write_line(page, "x + 5 = 10", 170, 760, 120, PEN_BLUE, rng)
    write_line(page, "y = 2 × 3", 170, 1110, 120, PEN_BLUE, rng)
    write_line(page, "HELLO", 170, 1460, 120, PEN_BLUE, rng)
    pages.append(page)

    page = ruled_paper(width, height, 88, margin=110)
    write_line(page, "12 ÷ 4 = 3", 170, 640, 120, PEN_BLUE, rng)
    write_line(page, "CSE 445", 170, 1000, 120, PEN_BLUE, rng)
    pages.append(page)
    pages[0].save(OUT_DIR / "teacher_notes.pdf", save_all=True, append_images=pages[1:], resolution=150)


def board_photo(rng) -> None:
    width, height = 1280, 620
    noise = rng.normal(0, 7, (height, width, 1))  # board texture, same on all channels
    board = Image.fromarray(np.clip(np.array([38.0, 62.0, 50.0]) + noise, 0, 255).astype(np.uint8))
    smudges = Image.new("RGBA", board.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(smudges)
    for _ in range(14):
        cx, cy = int(rng.uniform(0, width)), int(rng.uniform(0, height))
        rx, ry = int(rng.uniform(60, 220)), int(rng.uniform(20, 60))
        draw.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=(220, 225, 215, 14))
    board = Image.alpha_composite(board.convert("RGBA"), smudges.filter(ImageFilter.GaussianBlur(18))).convert("RGB")
    write_line(board, "7 × 8 = 56", 150, 410, 150, CHALK, rng)
    board = board.filter(ImageFilter.GaussianBlur(0.8))
    board.save(OUT_DIR / "board_photo.jpg", quality=85)


def student_word(rng) -> None:
    paper = ruled_paper(980, 300, 75)
    write_line(paper, "HELLO", 90, 220, 130, PEN_BLACK, rng)
    paper.save(OUT_DIR / "student_word.png", optimize=True)


def check_letter(rng) -> None:
    paper = ruled_paper(420, 420, 70)
    write_line(paper, "A", 135, 320, 240, PEN_BLUE, rng, stroke=3)
    paper.save(OUT_DIR / "check_letter_A.png", optimize=True)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(445)
    teacher_notes(rng)
    board_photo(rng)
    student_word(rng)
    check_letter(rng)
    for path in sorted(OUT_DIR.iterdir()):
        print(f"{path.name:22s} {path.stat().st_size / 1024:7.1f} KB")


if __name__ == "__main__":
    main()
