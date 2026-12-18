"""Guards for the EMNIST data preparation used to train the text model."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "training"))

from train_model import BALANCED_LABELS, emnist_to_model_format, label_names  # noqa: E402


def test_emnist_images_are_transposed_not_mirrored():
    # EMNIST stores each image transposed: stored[r, c] == upright[c, r].
    upright = np.zeros((28, 28), dtype=np.uint8)
    upright[2:6, 2:20] = 255  # a bar at the top-left
    stored = upright.T[np.newaxis, :, :, np.newaxis]
    fixed = emnist_to_model_format(stored)[0, :, :, 0]
    assert np.array_equal(fixed, upright.astype(np.float32) / 255.0)


def test_balanced_labels_are_characters():
    labels = label_names("balanced", 47)
    assert labels[:3] == ["0", "1", "2"]
    assert labels[10] == "A" and labels[35] == "Z"
    assert labels[36:] == list("abdefghnqrt")
    assert len(set(BALANCED_LABELS)) == 47


def test_letters_labels():
    labels = label_names("letters", 37)
    assert labels[1] == "A" and labels[26] == "Z" and labels[0] == "?"
