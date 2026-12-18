"""Image preprocessing utilities.

Owner: Imtiaz

Turns a raw image (photo, scan, upload) into the format agreed in
docs/architecture.md: NumPy float32 array of shape (size, size), values 0-1,
white ink (1.0) on a black background (0.0), character centred in a square.

Both models are trained on images that went through this same function
(see training/), so an uploaded photo reaches the model looking exactly like
the training data.
"""
import os

import cv2
import numpy as np
from PIL import Image, ImageOps

# Empty border kept around the character, as a fraction of the output size.
# For size 28 this is 4 pixels on each side, so the character fills the
# middle 20x20 box -- the same layout as MNIST/EMNIST.
MARGIN = 0.15

# Smallest brightness difference (0-255) between ink and paper that we still
# count as handwriting. Below this the image is treated as blank.
MIN_CONTRAST = 30

# Thinnest stroke (in pixels of a 28x28 output) we let through. A pen photo
# shrunk to 28x28 often leaves strokes about 1 pixel wide, while EMNIST
# training strokes are about 4.5 pixels wide (measured: median 4.5, 10th
# percentile 3.9). Thinner strokes are thickened to this width first.
MIN_STROKE = 3.5

# Photos are shrunk so their longest side is at most this many pixels.
MAX_SIDE = 600

# Images at least this big (shortest side, after shrinking) are treated as
# photos: shadows and uneven light are removed before finding the ink.
FLATTEN_MIN_SIDE = 200


def load_grayscale(image):
    # load an image and return a 2d grayscale numpy array (uint8, 0-255)
    # accepts: file path, PIL image, NumPy array, or an open file
    # (for example a Streamlit uploaded file)
    if isinstance(image, (str, os.PathLike)):
        image = Image.open(image)
    elif isinstance(image, np.ndarray):
        if image.size == 0:
            raise ValueError("Image is empty")
        if image.ndim not in (2, 3):
            raise ValueError(f"Expected a 2D or 3D array, got {image.ndim}D")
        array = np.asarray(image)
        if np.issubdtype(array.dtype, np.floating) and array.max() <= 1.0:
            array = array * 255.0  # 0-1 floats -> 0-255
        image = Image.fromarray(np.clip(array, 0, 255).astype(np.uint8))
    elif hasattr(image, "read"):
        image = Image.open(image)
    elif not isinstance(image, Image.Image):
        raise TypeError(
            f"Expected a file path, PIL image, NumPy array or file, "
            f"got {type(image).__name__}"
        )
    # phone photos store their rotation separately; apply it
    gray = ImageOps.exif_transpose(image).convert("L")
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


def shrink_large(array, max_side=MAX_SIDE):
    # Phone photos are 1000-4000 pixels; the model only needs 28. Shrinking
    # first makes the next steps fast and smooths camera noise.
    height, width = array.shape
    scale = max_side / max(height, width)
    if scale >= 1:
        return array
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    return cv2.resize(array, size, interpolation=cv2.INTER_AREA)


def flatten_lighting(array):
    # Remove shadows and uneven light from a photo.
    # Returns the image as dark ink on an evenly white (255) background,
    # or None if it is not a photo-sized image (small images such as the
    # 28x28 training images are already clean and keep the simple path).
    #
    # How: a big median filter gives the paper brightness at each point
    # (in any big window most pixels are paper, so the median is paper, even
    # in a shadow). Ink strength = how far a pixel is from the local paper,
    # so a shadow is not ink, and a light pencil line on bright paper still is.
    height, width = array.shape
    if min(height, width) < FLATTEN_MIN_SIDE:
        return None
    # Big window (half the image): light changes slowly across a page, and a
    # thick marker stroke must stay well under half of the window.
    k = min(255, max(15, min(height, width) // 2)) | 1
    paper = cv2.medianBlur(array, k).astype(np.int16)
    img = array.astype(np.int16)
    dark_ink, light_ink = paper - img, img - paper
    # the ink is the colour with more pixels clearly away from the paper
    # (dark pen on paper, or light chalk on a dark board)
    if (light_ink > MIN_CONTRAST).sum() > (dark_ink > MIN_CONTRAST).sum():
        strength = light_ink
    else:
        strength = dark_ink
    return (255 - np.clip(strength, 0, 255)).astype(np.uint8)


def remove_specks(mask):
    # Photos have dust and dots away from the writing. Keep the big strokes,
    # and small pieces only if they are close to them (the dot of an "i",
    # the two bars of "="). Drop small pieces far away.
    count, labels, stats, centers = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if count <= 2:
        return mask
    # Pieces touching the photo's edge are usually the table, the page edge
    # or a finger. Ignore them -- unless that would leave nothing.
    height, width = mask.shape
    left, top = stats[1:, cv2.CC_STAT_LEFT], stats[1:, cv2.CC_STAT_TOP]
    right = left + stats[1:, cv2.CC_STAT_WIDTH]
    bottom = top + stats[1:, cv2.CC_STAT_HEIGHT]
    on_edge = (left == 0) | (top == 0) | (right == width) | (bottom == height)
    if not on_edge.all():
        stats[1:, cv2.CC_STAT_AREA][on_edge] = 0
        labels = np.where(np.isin(labels, np.flatnonzero(on_edge) + 1), 0, labels)
    areas = stats[1:, cv2.CC_STAT_AREA]
    big = np.flatnonzero(areas >= 0.1 * areas.max()) + 1
    x0 = stats[big, cv2.CC_STAT_LEFT].min()
    y0 = stats[big, cv2.CC_STAT_TOP].min()
    x1 = (stats[big, cv2.CC_STAT_LEFT] + stats[big, cv2.CC_STAT_WIDTH]).max()
    y1 = (stats[big, cv2.CC_STAT_TOP] + stats[big, cv2.CC_STAT_HEIGHT]).max()
    reach = 0.3 * max(x1 - x0, y1 - y0)
    keep = np.zeros(count, dtype=bool)
    keep[big] = True
    for i in range(1, count):
        cx, cy = centers[i]
        inside = x0 <= cx <= x1 and y0 <= cy <= y1
        near = x0 - reach <= cx <= x1 + reach and y0 - reach <= cy <= y1 + reach
        tiny = areas[i - 1] < 0.005 * areas.max()  # dust, much smaller than any pen dot
        if inside or (near and not tiny):
            keep[i] = True
    return keep[labels]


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


def stroke_width(mask):
    # Average stroke width of the ink, in pixels.
    # For a stroke of width w, the distance from its pixels to the nearest
    # background pixel averages about w / 4.
    padded = np.pad(mask.astype(np.uint8), 1)
    distance = cv2.distanceTransform(padded, cv2.DIST_L2, 3)
    inside = distance[padded > 0]
    return 4.0 * float(inside.mean()) if inside.size else 0.0


def thicken_thin_strokes(ink, mask, scale, min_stroke=MIN_STROKE):
    # If the strokes would be thinner than min_stroke after shrinking by
    # `scale`, widen them (grey dilation) at full resolution first.
    width_after = stroke_width(mask) * scale
    if width_after >= min_stroke or scale <= 0:
        return ink
    grow = (min_stroke - width_after) / scale  # extra width needed, full-res px
    radius = int(np.ceil(grow / 2))
    if radius < 1:
        return ink
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    padded = np.pad(ink, radius)
    return cv2.dilate(padded, kernel)


def preprocess_image(image, size=28, threshold=None):
    """Prepare a raw image for the recognizers.

    Steps: grayscale -> dark ink check -> threshold -> crop to ink ->
    invert to white ink on black -> thicken thin strokes -> pad to square ->
    resize into the middle box -> scale to 0-1 -> add empty border.

    threshold: None (default) picks it automatically with Otsu's method,
    so faint or low-contrast handwriting still works. Pass a number
    (0-255) to use a fixed threshold instead.

    Returns a float32 array of shape (size, size).
    Raises ValueError if no handwriting is found.
    """
    if isinstance(size, bool) or not isinstance(size, (int, np.integer)) or size < 1:
        raise ValueError(f"size must be a positive integer, got {size!r}")
    size = int(size)

    gray = shrink_large(load_grayscale(image))
    flat = flatten_lighting(gray)
    gray = flat if flat is not None else make_dark_ink(gray)
    if threshold is None:
        threshold = otsu_threshold(gray)
    mask = to_ink_mask(gray, threshold)
    if flat is not None and mask.any():
        mask = remove_specks(mask)

    if not mask.any():
        raise ValueError("No visible handwriting was detected in the image.")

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

    margin = int(round(size * MARGIN))
    inner = max(1, size - 2 * margin)
    ink = thicken_thin_strokes(ink, mask, inner / max(ink.shape))

    square = pad_to_square(ink)

    # shrink the character into the inner box, then paste it in the middle
    # of a black (size x size) image so the border stays empty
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
