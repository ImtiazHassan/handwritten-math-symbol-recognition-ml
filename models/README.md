# Trained Models

Place generated artifacts in this directory. No model files or accuracy results are committed because the project has not fabricated trained weights or metrics.

## Character model

Run:

```bash
python training/train_model.py --variant balanced --epochs 12
```

This downloads EMNIST through TensorFlow Datasets and writes:

- `character_model.keras`
- `character_labels.json`
- `../results/character_confusion_matrix.png`
- `../results/evaluation.txt`

## Math symbol model

For a small synthetic dataset, run:

```bash
python training/train_math.py --samples-per-symbol 400 --epochs 15
```

This trains `+`, `-`, `×`, `÷`, and `=` using documented TrueType-font samples.

For a real labeled dataset, place folder-class data as:

```text
data/math-symbols/+/*.png
data/math-symbols/-/*.png
data/math-symbols/×/*.png
data/math-symbols/÷/*.png
data/math-symbols/=/*.png
```

Then run:

```bash
python training/train_math.py --dataset-dir data/math-symbols --epochs 15
```

Training writes `math_symbol_model.keras`, `math_labels.json`, and `../results/math_evaluation.txt`.
