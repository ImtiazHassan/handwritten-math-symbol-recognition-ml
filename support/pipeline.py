"""End-to-end recognition pipeline.

Owner: Imtiaz

main.py calls only run_pipeline(). It picks the right recognizer for the
mode, preprocesses the raw image to that recognizer's INPUT_SIZE, and returns
the recognizer's dictionary. See docs/architecture.md.
"""
from support import math_recognizer, text_recognizer
from support.preprocessing import preprocess_image

# mode -> (recognizer module, name of its recognize function)
RECOGNIZERS = {
    "text": (text_recognizer, "recognize_text"),
    "math": (math_recognizer, "recognize_math"),
}


def get_recognizer(mode):
    # return (recognize function, input size) for a mode
    if mode not in RECOGNIZERS:
        raise ValueError(
            f"Unknown mode {mode!r}. Use one of: {', '.join(RECOGNIZERS)}"
        )
    module, function_name = RECOGNIZERS[mode]
    recognize = getattr(module, function_name, None)
    size = getattr(module, "INPUT_SIZE", None)

    # a module that does not follow the agreed interface yet gives a
    # clear message instead of a confusing crash
    if recognize is None or size is None:
        raise NotImplementedError(
            f"{module.__name__} does not provide {function_name}() and "
            f"INPUT_SIZE yet (see docs/architecture.md)"
        )
    return recognize, size


def run_pipeline(image, mode):
    """Recognize the handwriting in a raw image.

    image: file path, PIL image, NumPy array, or uploaded file
    mode:  "text" or "math"

    Returns the recognizer's dictionary, e.g. {"label": "+", "confidence": 0.93}.
    Raises ValueError for an unknown mode or an image with no handwriting.
    """
    recognize, size = get_recognizer(mode)
    processed = preprocess_image(image, size)

    if not processed.any():
        raise ValueError("No handwriting found in the image")

    return recognize(processed)
