# Datasets

The character trainer downloads EMNIST automatically with TensorFlow Datasets. It does not require a manually downloaded archive.

For a real math-symbol dataset, create class folders beneath `data/math-symbols/`, such as:

```text
data/math-symbols/+/
data/math-symbols/-/
data/math-symbols/×/
data/math-symbols/÷/
data/math-symbols/=/
```

Supported image types are PNG, JPG, JPEG, and BMP. The trainer accepts an optional `--dataset-dir` argument and reports the actual test accuracy.

If no real math dataset is prepared quickly, `training/train_math.py` can train a smaller CNN on synthetic font-generated samples. That behavior is explicit and separate from real handwritten test data.
