# Tests for image preprocessing.

import numpy as np
import pytest
from PIL import Image, ImageDraw

from support.preprocessing import (
    preprocess_image, load_grayscale, to_ink_mask, otsu_threshold,
    stroke_width, thicken_thin_strokes, MIN_STROKE, flatten_lighting,
)


def make_line_image():
    # White 100x60 image with a black diagonal line, used by several tests.
    img = Image.new("RGB", (100, 60), "white")
    ImageDraw.Draw(img).line([(10, 10), (90, 50)], fill="black", width=3)
    return img


# step 1: load_grayscale

def test_load_grayscale_returns_2d_uint8():
    # Pillow size is (width, height) ; numpy shape is (height, width)
    arr = load_grayscale(make_line_image())
    assert arr.shape == (60, 100)
    assert arr.dtype == np.uint8
    assert arr.min() == 0       # black line
    assert arr.max() == 255     # white bg


def test_load_grayscale_rejects_wrong_type():
    with pytest.raises(TypeError):
        load_grayscale(42)


def test_load_grayscale_rejects_empty_image():
    with pytest.raises(ValueError):
        load_grayscale(Image.new("RGB", (0, 0)))


# step 2: to_ink_mask

def test_to_ink_mask_marks_dark_pixels_as_ink():
    mask = to_ink_mask(load_grayscale(make_line_image()))
    assert mask.shape == (60, 100)
    assert mask.dtype == bool
    assert not mask[0, 0]      # corner is white background
    assert mask[10, 10]        # start of the line is ink
    assert mask.sum() > 0      # some ink was found


def test_to_ink_mask_respects_threshold():
    # A mid-grey pixel (100) is ink at threshold 128, background at threshold 50
    grey = np.full((5, 5), 100, dtype=np.uint8)
    assert to_ink_mask(grey, threshold=128).all()
    assert not to_ink_mask(grey, threshold=50).any()

def test_load_grayscale_accepts_numpy_array():
    arr = load_grayscale(np.full((4, 6, 3), 200, dtype=np.uint8))
    assert arr.shape == (4, 6)
    assert (arr == 200).all()


def test_load_grayscale_accepts_open_file(tmp_path):
    # Streamlit gives the app an open file, not a path
    path = tmp_path / "digit.png"
    make_line_image().save(path)
    with open(path, "rb") as f:
        assert load_grayscale(f).shape == (60, 100)


# step 3: preprocess_image (the agreed output format)

def test_preprocess_image_returns_agreed_format():
    out = preprocess_image(make_line_image(), 28)
    assert out.shape == (28, 28)
    assert out.dtype == np.float32
    assert out.min() >= 0.0
    assert out.max() == pytest.approx(1.0)


def test_preprocess_image_makes_white_ink_on_black():
    out = preprocess_image(make_line_image(), 28)
    # corners are background -> black (0.0)
    assert out[0, 0] == 0.0
    assert out[-1, -1] == 0.0
    # the line goes through the centre -> bright ink there
    assert out[14, 14] > 0.5


def test_preprocess_image_centres_the_character():
    # a small dot in the top-left corner should end up in the middle
    img = Image.new("L", (100, 100), 255)
    ImageDraw.Draw(img).rectangle([5, 5, 15, 15], fill=0)
    out = preprocess_image(img, 28)
    rows, cols = np.nonzero(out > 0.5)
    assert abs(rows.mean() - 13.5) < 1.5
    assert abs(cols.mean() - 13.5) < 1.5
    # the margin keeps the border empty
    assert out[0].max() == 0.0 and out[:, 0].max() == 0.0


def test_preprocess_image_handles_light_ink_on_dark():
    # same drawing, colours swapped (like an EMNIST sample)
    normal = preprocess_image(make_line_image(), 28)
    inverted_img = Image.fromarray(255 - load_grayscale(make_line_image()))
    inverted = preprocess_image(inverted_img, 28)
    assert np.allclose(normal, inverted, atol=1e-5)


def test_preprocess_image_blank_raises_clear_error():
    with pytest.raises(ValueError, match="No visible handwriting"):
        preprocess_image(Image.new("L", (50, 50), 255), 28)


def test_preprocess_image_respects_size():
    assert preprocess_image(make_line_image(), 45).shape == (45, 45)


@pytest.mark.parametrize("bad_size", [0, -5, 2.5, "28", True])
def test_preprocess_image_rejects_bad_size(bad_size):
    with pytest.raises(ValueError):
        preprocess_image(make_line_image(), bad_size)


# step 4: automatic threshold (Otsu) for faint / low-contrast images

def make_line_image_with(ink, paper):
    # same line drawing as make_line_image, with chosen grey levels
    img = Image.new("L", (100, 60), paper)
    ImageDraw.Draw(img).line([(10, 10), (90, 50)], fill=ink, width=3)
    return img


def test_otsu_threshold_splits_ink_and_paper():
    arr = load_grayscale(make_line_image_with(ink=170, paper=220))
    t = otsu_threshold(arr)
    assert 170 < t <= 220
    mask = to_ink_mask(arr, t)
    assert mask[10, 10] and not mask[0, 0]


def test_otsu_threshold_returns_zero_for_blank_paper():
    # grey paper with tiny noise is not handwriting
    rng = np.random.default_rng(0)
    paper = rng.integers(200, 210, size=(50, 50), dtype=np.uint8)
    assert otsu_threshold(paper) == 0


def test_faint_pencil_is_found():
    # light grey pencil on white paper: a fixed threshold of 128 misses it
    faint = make_line_image_with(ink=170, paper=220)
    with pytest.raises(ValueError, match="No visible handwriting"):
        preprocess_image(faint, 28, threshold=128)

    out = preprocess_image(faint, 28)
    expected = preprocess_image(make_line_image(), 28)
    assert out.max() == pytest.approx(1.0)
    assert np.abs(out - expected).max() < 0.05


def test_dim_photo_is_found():
    # dark grey paper (dim lighting) with dark ink
    out = preprocess_image(make_line_image_with(ink=40, paper=110), 28)
    expected = preprocess_image(make_line_image(), 28)
    assert out[0, 0] == 0.0                  # paper -> black
    assert np.abs(out - expected).max() < 0.05


def test_blank_grey_paper_is_not_handwriting():
    rng = np.random.default_rng(1)
    paper = rng.integers(180, 195, size=(60, 60), dtype=np.uint8)
    with pytest.raises(ValueError, match="No visible handwriting"):
        preprocess_image(paper, 28)


def test_otsu_threshold_picks_middle_of_gap():
    # black ink (20) on white paper (250): any threshold between them works,
    # but the middle keeps soft stroke edges, the bottom edge would lose them
    arr = load_grayscale(make_line_image_with(ink=20, paper=250))
    assert 100 < otsu_threshold(arr) < 170


# step 5: merged from main (app compatibility)

def test_preprocess_default_size_is_28():
    assert preprocess_image(make_line_image()).shape == (28, 28)


def test_preprocess_accepts_float_array_0_to_1():
    # a float image in 0-1 (e.g. already scaled) is not mistaken for black
    arr = np.ones((40, 60), dtype=np.float32)
    arr[12:28, 20:40] = 0.0
    out = preprocess_image(arr)
    assert out.max() == pytest.approx(1.0)


def test_preprocess_rejects_invalid_input():
    with pytest.raises(TypeError):
        preprocess_image(object())


def test_preprocess_rejects_empty_array():
    with pytest.raises(ValueError, match="empty"):
        preprocess_image(np.array([]))


# step 6: thin strokes are thickened to match the training data

def test_thin_pen_strokes_are_thickened():
    # a 2-pixel pen line on a big photo would be <1 pixel wide at 28x28
    img = Image.new("L", (400, 400), 250)
    ImageDraw.Draw(img).line([(200, 40), (200, 360)], fill=20, width=2)
    out = preprocess_image(img, 28)
    assert stroke_width(out > 0.5) >= MIN_STROKE - 1.0


def test_thick_strokes_are_left_alone():
    # a 20-pixel marker stroke shrunk by half is still 10 pixels wide
    mask = np.zeros((100, 100), dtype=bool)
    mask[10:90, 40:60] = True
    ink = mask.astype(np.float32)
    assert thicken_thin_strokes(ink, mask, scale=0.5) is ink


# from main (Muntaha): notebook lines must not count as ink

def test_ruled_lines_do_not_shrink_the_letter():
    # Blue ruled lines are only slightly darker than the paper; they must not
    # count as ink, or the crop spans the whole page and the letter shrinks.
    page = Image.new("RGB", (400, 400), (252, 251, 246))
    draw = ImageDraw.Draw(page)
    for y in range(40, 400, 70):
        draw.line([(0, y), (400, y)], fill=(205, 218, 238), width=2)
    draw.line([(150, 300), (200, 110), (250, 300)], fill=(28, 45, 120), width=12)  # an "A"-like shape
    result = preprocess_image(page, 28)
    ink_rows = int((result > 0.3).any(axis=1).sum())
    # the letter fills the middle 20x20 box (4-pixel border), not a thin strip
    assert ink_rows >= 18, "the tall letter should fill most of the 20-pixel box"


# step 7: phone photos -- shadows, thin pen lines, dust

def make_shaded_photo(draw, dust=True):
    # 900x900 "photo": paper getting darker to the right (shadow) plus noise,
    # a thin pen drawing, and optionally two specks of dust far away
    rng = np.random.default_rng(0)
    _, xx = np.mgrid[0:900, 0:900]
    paper = 200 - 0.06 * xx + rng.normal(0, 3, (900, 900))
    img = Image.fromarray(np.clip(paper, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(img)
    draw(d)
    if dust:
        d.ellipse([80, 820, 84, 824], fill=90)
        d.ellipse([850, 60, 853, 63], fill=90)
    return img


def test_shaded_photo_with_thin_pen_is_found():
    # before the fix: the shadowed border flipped the colours, or Otsu split
    # light paper from shaded paper and reported "no handwriting"
    img = make_shaded_photo(lambda d: d.line([(450, 250), (450, 650)], fill=40, width=6))
    out = preprocess_image(img)
    rows = np.flatnonzero((out > 0.3).any(axis=1))
    cols = np.flatnonzero((out > 0.3).any(axis=0))
    assert rows.max() - rows.min() >= 18      # a tall line fills the 20-pixel box
    assert cols.max() - cols.min() <= 10      # and stays thin, not a filled page
    assert out[0, 0] == 0.0 and out[-1, -1] == 0.0


def test_loops_are_not_filled_in_photos():
    # the inside of a drawn loop is paper, not ink
    img = make_shaded_photo(lambda d: d.ellipse([300, 300, 600, 600], outline=40, width=6))
    out = preprocess_image(img)
    assert out[14, 14] < 0.2                  # centre of the "O" stays dark (paper)


def test_dust_is_removed_but_the_dot_of_i_is_kept():
    def letter_i(d):
        d.line([(450, 380), (450, 620)], fill=40, width=8)
        d.ellipse([440, 300, 460, 320], fill=40)

    out = preprocess_image(make_shaded_photo(letter_i))
    rows = np.flatnonzero((out > 0.3).any(axis=1))
    assert rows.min() <= 5 and rows.max() >= 22   # dot (top) and stem (bottom) both kept
    clean = preprocess_image(make_shaded_photo(letter_i, dust=False))
    assert np.abs(out - clean).max() < 0.05       # the far dust changed nothing


def test_small_images_skip_the_photo_path():
    # 28x28 training images must not go through flattening
    assert flatten_lighting(np.zeros((28, 28), np.uint8)) is None
