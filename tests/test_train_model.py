import numpy as np

from training.train_model import (
    EMNIST_BALANCED_LABELS,
    EMNIST_LETTERS_LABELS,
    class_mapping,
    emnist_to_model_format,
    split_train_validation,
)


def test_balanced_label_mapping_uses_actual_emnist_characters():
    labels, indices = class_mapping("balanced")

    assert labels == EMNIST_BALANCED_LABELS
    assert len(labels) == 47
    assert labels[18] == "I"
    assert labels[46] == "t"
    assert indices[18] == 18


def test_letters_label_mapping_skips_tfds_zero_class():
    labels, indices = class_mapping("letters")

    assert labels == EMNIST_LETTERS_LABELS
    assert len(labels) == 26
    assert indices[1] == 0
    assert indices[26] == 25


def test_emnist_format_matches_white_ink_on_black_inference_input():
    images = np.full((1, 28, 28, 1), 255, dtype=np.uint8)
    images[0, 10:18, 12:16, 0] = 0

    formatted = emnist_to_model_format(images)

    assert formatted.shape == (1, 28, 28, 1)
    assert formatted[0, 0, 0, 0] == 0.0
    assert formatted.max() == 1.0


def test_validation_split_is_deterministic_and_stratified():
    images = np.arange(200).reshape(100, 2)
    labels = np.repeat(np.arange(2), 50)

    x_train, x_val, y_train, y_val = split_train_validation(images, labels)
    repeated = split_train_validation(images, labels)

    np.testing.assert_array_equal(x_val, repeated[1])
    assert np.bincount(y_train).tolist() == [45, 45]
    assert np.bincount(y_val).tolist() == [5, 5]
