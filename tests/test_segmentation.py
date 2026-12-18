"""Tests for splitting a handwritten line into single symbols."""

import numpy as np
from PIL import Image, ImageDraw

from support.segmentation import as_paper_image, segment_line, to_dark_on_light


def line_image(width: int = 400, height: int = 120, paper: int = 255) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    image = Image.new("L", (width, height), paper)
    return image, ImageDraw.Draw(image)


def test_symbols_are_read_left_to_right():
    image, draw = line_image()
    for x in (300, 40, 170):  # drawn out of order on purpose
        draw.rectangle([x, 30, x + 40, 90], fill=0)
    result = segment_line(image)
    assert [s.box[0] for s in result.symbols] == sorted(s.box[0] for s in result.symbols)
    assert len(result.symbols) == 3


def test_equals_sign_stays_one_symbol():
    image, draw = line_image()
    draw.rectangle([100, 45, 180, 52], fill=0)
    draw.rectangle([100, 70, 180, 77], fill=0)
    result = segment_line(image)
    assert len(result.symbols) == 1


def test_division_sign_with_dots_stays_one_symbol():
    image, draw = line_image()
    draw.rectangle([100, 58, 180, 64], fill=0)
    draw.ellipse([132, 30, 146, 44], fill=0)
    draw.ellipse([132, 78, 146, 92], fill=0)
    assert len(segment_line(image).symbols) == 1


def test_wide_gap_marks_a_new_word():
    image, draw = line_image(width=520)
    for x in (20, 80, 300):
        draw.rectangle([x, 30, x + 40, 90], fill=0)
    spaces = [s.space_before for s in segment_line(image).symbols]
    assert spaces == [False, False, True]


def test_narrow_digit_does_not_split_a_number():
    # "= 10": the narrow "1" must not make the small gap before "0" look like a space.
    image, draw = line_image(width=520)
    draw.rectangle([20, 50, 80, 56], fill=0)  # "=" bars, short
    draw.rectangle([20, 70, 80, 76], fill=0)
    draw.rectangle([170, 20, 180, 100], fill=0)  # "1", narrow
    draw.rectangle([210, 20, 270, 100], fill=0)  # "0", 30 px later
    spaces = [s.space_before for s in segment_line(image).symbols]
    assert spaces == [False, True, False]


def test_small_specks_are_ignored():
    image, draw = line_image()
    draw.rectangle([100, 30, 150, 90], fill=0)
    draw.point([(300, 20), (350, 100)], fill=0)
    assert len(segment_line(image).symbols) == 1


def test_chalkboard_is_flipped_to_dark_on_light():
    image, draw = line_image(paper=40)
    draw.rectangle([100, 30, 150, 90], fill=235)
    result = segment_line(image)
    assert result.light_on_dark is True
    crop = np.asarray(result.symbols[0].image)
    assert crop[0, 0] == 255  # white margin
    assert crop.min() < 60  # dark ink


def test_crops_are_grayscale_with_white_margin():
    image, draw = line_image()
    draw.rectangle([100, 30, 150, 90], fill=0)
    crop = segment_line(image).symbols[0].image
    assert crop.mode == "L"
    pixels = np.asarray(crop)
    assert pixels[0].min() == 255 and pixels[-1].min() == 255
    assert crop.width > 51 and crop.height > 61


def test_blank_selection_gives_warning_not_error():
    image, _ = line_image()
    result = segment_line(image)
    assert result.symbols == []
    assert "No handwriting" in result.warnings[0]


def test_two_lines_trigger_a_warning():
    image, draw = line_image(width=400, height=400)
    for x in (40, 120, 200, 280):
        draw.rectangle([x, 40, x + 30, 80], fill=0)
    draw.rectangle([45, 200, 70, 380], fill=0)  # overlaps the first symbol's column
    draw.rectangle([45, 100, 70, 160], fill=0)
    result = segment_line(image)
    assert any("more than one line" in w for w in result.warnings)


def test_symbol_limit():
    image, draw = line_image(width=900)
    for x in range(10, 880, 40):
        draw.rectangle([x, 30, x + 20, 90], fill=0)
    result = segment_line(image, max_symbols=5)
    assert len(result.symbols) == 5
    assert "only the first 5" in result.warnings[0]


def test_paper_image_helpers():
    image, draw = line_image(paper=30)
    gray, flipped = to_dark_on_light(image.convert("RGB"))
    assert flipped and gray[0, 0] == 225
    assert as_paper_image(image).getpixel((0, 0)) == 225
