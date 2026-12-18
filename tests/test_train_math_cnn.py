import pytest

from training.train_math_cnn import select_classes


def test_select_classes_uses_minimum_training_support_and_stable_order(tmp_path):
    metadata = tmp_path / "metadata.csv"
    metadata.write_text(
        "crop,label,split\n"
        "a.png,z,train\n"
        "b.png,+,train\n"
        "c.png,z,train\n"
        "d.png,+,val\n"
        "e.png,rare,train\n",
        encoding="utf-8",
    )

    assert select_classes(metadata, min_train_samples=2) == ("z",)


def test_select_classes_rejects_missing_coverage(tmp_path):
    metadata = tmp_path / "metadata.csv"
    metadata.write_text("crop,label,split\na.png,rare,train\n", encoding="utf-8")

    with pytest.raises(ValueError, match="No labels have at least 2"):
        select_classes(metadata, min_train_samples=2)
