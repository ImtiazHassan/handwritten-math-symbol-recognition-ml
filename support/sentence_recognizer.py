"""Line-level English handwriting recognition using the pretrained TrOCR model."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from PIL import Image
from support.preprocessing import flatten_lighting, make_dark_ink, shrink_large

MODEL_ID = "microsoft/trocr-base-handwritten"


@lru_cache(maxsize=1)
def _load_model():
    """Load TrOCR once; model weights are cached locally by Hugging Face."""
    import torch
    from transformers import AutoProcessor, VisionEncoderDecoderModel

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = VisionEncoderDecoderModel.from_pretrained(MODEL_ID).to(device)
    model.eval()
    return processor, model, device


def recognize_sentence(image: Image.Image) -> str:
    """Transcribe one handwritten English line from a paper-style image.

    The first call downloads the pretrained model if it is not cached. Inference
    then runs locally. No confidence is returned because generation scores are
    not calibrated as sentence-level accuracy.
    """
    if not isinstance(image, Image.Image):
        raise TypeError("image must be a PIL image")

    grayscale = shrink_large(np.asarray(image.convert("L")))
    flattened = flatten_lighting(grayscale)
    grayscale = flattened if flattened is not None else make_dark_ink(grayscale)
    pixels = np.asarray(grayscale)
    if pixels.size == 0 or int(pixels.max()) - int(pixels.min()) < 30:
        raise ValueError("No visible handwriting was detected in the image.")
    grayscale_image = Image.fromarray(grayscale)

    import torch

    processor, model, device = _load_model()
    pixel_values = processor(images=grayscale_image.convert("RGB"), return_tensors="pt").pixel_values
    with torch.inference_mode():
        generated_ids = model.generate(
            pixel_values.to(device),
            num_beams=4,
            max_new_tokens=128,
        )
    transcription = processor.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()
    if not transcription:
        raise RuntimeError("The handwriting model returned an empty transcription.")
    return transcription


__all__ = ["MODEL_ID", "recognize_sentence"]
