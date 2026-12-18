# Trained models

The two models the app uses are committed (2.3 MB + 1 MB), so the app works
right after cloning. Other model files are generated locally and not committed.

## Files the app uses

| File | Made by | Classes | Test accuracy |
|---|---|---|---|
| `text_emnist_cnn.pt` | `training/train_text_cnn.py` (EMNIST Balanced) | 47 | 89.41% |
| `math_symbol_cnn.pt` | `training/train_math_symbols.py` (CROHME 2023 OffHME) | 90 | 90.88% |

Both scripts pass every training image through `support/preprocessing.py`
first, so training images match what the app sends to the models. The class
order is stored inside each checkpoint. Re-run the scripts only to retrain.

## CROHME / OffHME PyTorch math symbol CNN

`math_symbol_cnn.pt` is the checkpoint consumed by `support/math_recognizer.py`. It is generated locally by `training/train_math_cnn.py` and is gitignored because trained model binaries are not committed.

To build it, first download and extract CROHME 2023 OffHME as described in [`data/README.md`](../data/README.md), then run:

```powershell
python training\extract_offhme_symbols.py
python training\train_math_cnn.py --epochs 15 --patience 4 --augment
```

The trainer selects every label with at least 100 training crops by default
(`--min-train-samples` can adjust the threshold), then sorts labels to provide
a stable class order. The checkpoint stores that exact order, model weights,
best epoch, validation accuracy, and test accuracy. Rare labels below the
threshold are deliberately excluded rather than presented as supported.
The current 92-label checkpoint achieved 91.28% accuracy on 8,800 held-out
OffHME symbol crops; see the [evaluation report](../docs/math_model_baseline.md)
for macro and weighted F1 and the historical baseline.

Evaluation JSON and confusion matrix are written to the gitignored `data/processed/offhme_symbols/` directory. The checked-in baseline summary and measured metrics are in [`docs/math_model_baseline.md`](../docs/math_model_baseline.md).

## EMNIST character model

The character trainer downloads EMNIST through TensorFlow Datasets and writes `character_model.keras` and `character_labels.json`, plus `../results/character_confusion_matrix.png` and `../results/evaluation.txt`.

```bash
python training/train_model.py --variant balanced --epochs 12
```

The trainer maps EMNIST label IDs to their actual character names and converts
ink to the same white-on-black convention used by the shared image
preprocessor. The balanced variant supports one isolated digit, uppercase letter, or
dataset-distinct lowercase letter per image. Keep the model and label map
together in `models/`; the app uses digit templates only when this trained
model pair is absent.

## TensorFlow math symbol model

`training/train_math.py` supports either generated font samples or a folder-based dataset:

```bash
python training/train_math.py --samples-per-symbol 400 --epochs 15
```

For real labeled data, place class folders as described in [`data/README.md`](../data/README.md) and pass `--dataset-dir data/math-symbols`. This writes `math_symbol_model.keras`, `math_labels.json`, and `../results/math_evaluation.txt`.
