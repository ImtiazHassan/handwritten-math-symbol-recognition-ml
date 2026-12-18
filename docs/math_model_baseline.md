# Math Symbol CNN

## Current 92-class checkpoint

The current default model selects labels with at least 100 training crops and
stores its exact class order and metrics in the checkpoint. The selected run
covers 92 labels and was evaluated on 8,800 held-out symbol crops from the
source-image split described below.

| Metric | Result |
|---|---:|
| Best epoch | 13 of 15 |
| Validation accuracy | 90.89% |
| Held-out test accuracy | 91.28% |
| Test macro F1 | 87.18% |
| Test weighted F1 | 91.13% |
| Held-out symbol crops | 8,800 |
| Supported labels | 92 |

These are OffHME dataset results, not estimates of accuracy on new writers or
phone-camera images. Class support is uneven; some individual labels remain
difficult. Labels below the training-sample threshold, including `\\div`, are
not supported by this checkpoint.

The weakest test-class results include `\\times` (0.00 F1 on 24 crops),
`\\prime` (0.17 F1 on 43 crops), and `X` (0.40 F1 on 42 crops). The overall
accuracy therefore should not be read as uniform accuracy across all labels.

## Historical 41-class baseline

The metrics in this section document the earlier fixed 41-class model. They
are not measurements for the current expanded checkpoint; the models cover
different label sets.

## Dataset and preprocessing

This classifier uses the offline CROHME 2023 OffHME formula images and symbol-level boxes. The extraction script clips annotation boxes to image bounds, converts crops to grayscale, adds padding, resizes them proportionally to 28×28, and inverts them to white ink on black.

The split unit is the source formula image (seed 445): 8,000 images for training, 1,000 for validation, and 1,000 for testing. This yields 70,977 / 8,873 / 8,836 total symbol crops. No formula image appears in more than one split. The 41-class run uses 54,607 training, 6,724 validation, and 6,710 test crops after selecting the supported labels.

## Label set

The earlier model recognizes 41 classes: digits `0`–`9`; `+`, `-`, `=`, `x`; `(`, `)`, `[`, `]`; `/`, `COMMA`, `.`; the Latin labels `n`, `A`, `t`, `i`, `p`, `R`, `c`, `f`, `b`, `m`, `y`, `S`, `k`, `d`, `e`, `v`; and `\\alpha`, `\\sqrt`, `\\theta`, `\\pi`. Each selected class has at least 200 source examples overall. The checkpoint and [model README](../models/README.md) record the exact index order. Rare labels such as `\\div` are excluded due to insufficient examples.

## Model and evaluation

The classifier is a three-stage CNN trained with weighted cross-entropy and AdamW. Training used CPU, batch size 256, a maximum of 15 epochs, patience 4, and seed 445. The selected run used mild random rotation (±10°), scale (0.9–1.1), and translation (±10% of image width/height) on training batches only. The checkpoint was selected by validation accuracy; the test split was evaluated after the run was selected.

| Metric | Result |
|---|---:|
| Best epoch | 9 of 13 (early stopping) |
| Validation accuracy | 96.88% |
| Held-out test accuracy | 96.96% |
| Test macro F1 | 96.34% |
| Test weighted F1 | 96.96% |
| Held-out symbol crops | 6,710 |

Per-class F1 and the confusion matrix are generated in the gitignored `data/processed/offhme_symbols/` directory as `evaluation.json` and `confusion_matrix.csv`.

Run `python training/plot_math_evaluation.py` to regenerate the report figures from those outputs:

- [Row-normalized confusion matrix](math_confusion_matrix.svg)
- [Per-class test F1 and support](math_per_class_f1.svg)

## Historical 41-class error analysis

The largest off-diagonal counts in the held-out confusion matrix were `(` → `c` (24 examples), `c` → `(` (16), `/` → `1` (16), `(` → `1` (13), and `COMMA` → `1` (11). The lowest class F1 scores were `c` (80.93%; 103 test examples), `.` (86.11%; 38), `/` (87.15%; 97), and `8` (87.50%; 15). The dataset annotations and 28×28 isolated crops may make some shapes visually similar; inspect the corresponding crops before attributing these errors to a specific cause. The augmentation run improved validation accuracy by 0.11 percentage points over the unaugmented run. Further tuning should continue to use validation accuracy and leave the held-out test split untouched.

## Scope and limitations

These scores describe a held-out split from OffHME, not performance on new writers or other CROHME subsets. The task classifies a single already-cropped symbol; it does not locate symbols in a full equation or reconstruct equation layout. Some classes have small test support, so their per-class scores are less stable; for example, `8` has only 15 test examples. The historical model's 41-label coverage is limited and does not include rare operators such as `\\div`.

## Reproducing

From the repository root, download/extract CROHME as described in [data/README.md](../data/README.md), then run:

```powershell
python training\extract_offhme_symbols.py
python training\train_math_cnn.py --epochs 15 --patience 4 --augment --min-train-samples 100
```

The crops, metadata, evaluation JSON, and confusion matrix are generated under the gitignored `data/processed/offhme_symbols/` directory. The model checkpoint is generated at the gitignored `models/math_symbol_cnn.pt` path.

## Testing with handwriting outside the dataset

Follow the [external-writer evaluation protocol](external-writer-evaluation.md)
for participant permissions, collection guidance, a manifest template, and
responsible reporting. No external-writer results are currently available.

Create a CSV manifest with one isolated symbol image and its true label per row:

```text
crop,label
sample_01.png,+
sample_02.png,\sqrt
```

Place the image paths relative to the manifest and run:

```powershell
python training/evaluate_math_samples.py --manifest external_samples.csv --output external_results.json
```

The script accepts dark ink on white or white ink on black images, compensates
for mild background shading, crops and centers the symbol, and reports top-1
accuracy, macro-averaged precision/recall/F1, per-class metrics, a confusion
matrix, and every prediction. It checks manifest labels against the checkpoint
before scoring. This validation is separate from the held-out OffHME test and
should use people outside the team as agreed in the project plan.
