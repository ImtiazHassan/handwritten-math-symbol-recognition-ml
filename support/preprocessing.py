"""Image preprocessing utilities.

Owner: Imtiaz

Turns a raw image (photo, scan, upload) into the format agreed in
docs/architecture.md: NumPy float32 array of shape (size, size), values 0-1,
white ink (1.0) on a black background (0.0), character centred in a square.
"""
import os

from PIL import Image
import numpy as np

# Empty border kept around the character, as a fraction of the output size.
# For size 28 this is 4 pixels on each side, so the character fills the
# middle 20x20 box -- the same layout as MNIST/EMNIST.
MARGIN = 0.15

# Smallest brightness difference (0-255) between ink and paper that we still
# count as handwriting. Below this the image is treated as blank.
MIN_CONTRAST = 30


def load_grayscale(image):
    # load an image and return a 2d grayscale numpy array (uint8, 0-255)
    # accepts: file path, PIL image, NumPy array, or an open file
    # (for example a Streamlit uploaded file)
    if isinstance(image, (str, os.PathLike)):
        image = Image.open(image)
    elif isinstance(image, np.ndarray):
        if image.ndim not in (2, 3):
            raise ValueError(f"Expected a 2D or 3D array, got {image.ndim}D")
        image = Image.fromarray(np.asarray(image, dtype=np.uint8))
    elif hasattr(image, "read"):
        image = Image.open(image)
    elif not isinstance(image, Image.Image):
        raise TypeError(
            f"Expected a file path, PIL image, NumPy array or file, "
            f"got {type(image).__name__}"
        )
    gray = image.convert("L")
    array = np.asarray(gray)

    if array.shape[0] == 0 or array.shape[1] == 0:
        raise ValueError("Image is empty (zero height or width)")

    return array


def to_ink_mask(array, threshold=128):
    #Return a true/false mask where true means ink (pixels which are darker than threshold)
    mask = array < threshold
    return mask


def otsu_threshold(array, min_contrast=MIN_CONTRAST):
    # Pick the threshold automatically (Otsu's method).
    # Try every grey level t and split the pixels into "dark" (<= t) and
    # "light" (> t). Choose the t where the two groups are most different
    # from each other. This works for faint pencil and dim photos, where a
    # fixed 128 finds no ink at all.
    #
    # Returns a value for to_ink_mask (ink = pixels below it).
    # Returns 0 (= no ink) if the image has no real contrast, so blank
    # paper is not turned into "ink".
    hist = np.bincount(array.ravel(), minlength=256).astype(np.float64)
    levels = np.arange(256)

    count_dark = np.cumsum(hist)
    count_light = count_dark[-1] - count_dark
    sum_dark = np.cumsum(hist * levels)
    sum_light = sum_dark[-1] - sum_dark

    with np.errstate(divide="ignore", invalid="ignore"):
        mean_dark = sum_dark / count_dark
        mean_light = sum_light / count_light
        between = count_dark * count_light * (mean_light - mean_dark) ** 2
    between = np.nan_to_num(between)

    # if there is an empty gap between ink and paper grey levels, every t in
    # the gap scores the same; take the middle of the gap, not its first
    # value, so soft (blurry) stroke edges are still counted as ink
    best = np.flatnonzero(between >= between.max() * (1 - 1e-9))
    t = int(best[len(best) // 2])
    if between[t] == 0 or mean_light[t] - mean_dark[t] < min_contrast:
        return 0
    return t + 1


def make_dark_ink(array):
    # Make sure the ink is darker than the background.
    # A normal photo is dark pen on white paper: nothing to do.
    # If the image is light ink on a dark background (like EMNIST),
    # flip it so the rest of the steps always see dark ink.
    # The border pixels are almost always background. If the border is
    # darker than the image on average, the background is the dark part.
    # (Comparing with the average, not with 128, also works for dim photos.)
    border = np.concatenate([array[0], array[-1], array[:, 0], array[:, -1]])
    if border.mean() < array.mean():
        return 255 - array
    return array


def crop_to_ink(array, mask):
    # cut away the empty space around the ink
    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)
    top, bottom = np.where(rows)[0][[0, -1]]
    left, right = np.where(cols)[0][[0, -1]]
    return array[top:bottom + 1, left:right + 1], mask[top:bottom + 1, left:right + 1]


def pad_to_square(array):
    # put the character in the middle of a square black canvas
    # (so resizing later does not stretch it)
    height, width = array.shape
    side = max(height, width)
    canvas = np.zeros((side, side), dtype=np.float32)
    top = (side - height) // 2
    left = (side - width) // 2
    canvas[top:top + height, left:left + width] = array
    return canvas


def preprocess_image(image, size, threshold=None):
    """Prepare a raw image for the recognizers.

    Steps: grayscale -> dark ink check -> threshold -> crop to ink ->
    invert to white ink on black -> pad to square -> resize into the
    middle box -> scale to 0-1 -> add empty border.

    threshold: None (default) picks it automatically with Otsu's method,
    so faint or low-contrast handwriting still works. Pass a number
    (0-255) to use a fixed threshold instead.

    Returns a float32 array of shape (size, size). A blank image (no ink
    found) returns all zeros.
    """
    if isinstance(size, bool) or not isinstance(size, int) or size < 1:
        raise ValueError(f"size must be a positive integer, got {size!r}")

    gray = make_dark_ink(load_grayscale(image))
    if threshold is None:
        threshold = otsu_threshold(gray)
    mask = to_ink_mask(gray, threshold)

    if not mask.any():
        return np.zeros((size, size), dtype=np.float32)

    # how bright the paper is: the typical non-ink pixel
    # (white paper is ~255, a dim photo might be ~120)
    paper = float(np.median(gray[~mask])) if (~mask).any() else 255.0

    gray, mask = crop_to_ink(gray, mask)

    # invert and stretch: the darkest ink becomes 1.0, paper becomes 0.0.
    # Measuring from the paper colour (not from pure white) means faint
    # pencil on grey paper gets the same strong strokes as black pen.
    # We keep the grey level of ink pixels so stroke edges stay smooth.
    darkest = float(gray[mask].min())
    contrast = max(paper - darkest, 1.0)
    ink = np.clip((paper - gray.astype(np.float32)) / contrast, 0.0, 1.0)
    ink[~mask] = 0.0

    square = pad_to_square(ink)

    # shrink the character into the inner box, then paste it in the middle
    # of a black (size x size) image so the border stays empty
    margin = int(round(size * MARGIN))
    inner = max(1, size - 2 * margin)
    resized = Image.fromarray(square).resize(
        (inner, inner), Image.Resampling.LANCZOS
    )
    character = np.clip(np.asarray(resized, dtype=np.float32), 0.0, 1.0)

    # thin strokes get faint when shrunk a lot, so stretch the
    # brightest ink back to 1.0
    if character.max() > 0:
        character = character / character.max()

    result = np.zeros((size, size), dtype=np.float32)
    start = (size - inner) // 2
    result[start:start + inner, start:start + inner] = character
    return result
