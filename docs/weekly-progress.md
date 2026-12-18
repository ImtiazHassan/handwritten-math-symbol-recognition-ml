# Weekly Progress

## Week 7 — Math symbol recognition (Sonali)

**Updated:** December 4, 2026

| Deliverable | Status |
|---|---|
| CROHME OffHME crop extraction and source-image train/validation/test split | Complete |
| 41-label math-symbol CNN and inference checkpoint | Complete |
| Training script with optional training-only affine augmentation | Complete |
| Held-out evaluation, per-class metrics, and confusion matrix | Complete |
| Math model report section and reproducible evaluation figures | Complete |
| Shared preprocessing and end-to-end pipeline integration | Complete |
| Programming Hero-inspired responsive Streamlit interface | Complete |
| Evaluation on writers outside OffHME | Remaining; needs new samples and team review |

The selected augmented model reached 96.88% validation accuracy, 96.96% held-out test accuracy, and 96.34% test macro F1. See [the detailed math model report](math_model_baseline.md) and [dataset instructions](../data/README.md).

## Muntaha — application, testing and documentation

| Week | Done |
|---|---|
| 1 | Streamlit skeleton: upload, preview, mode selection; first README |
| 2–3 | App shows predictions and readable error messages; connected to the shared `run_pipeline` |
| 4 | Output display, correction field, LaTeX rendering |
| 5–6 | **Chalk & Ink** app (`chalk_ink.py`, second app next to InkMind in `main.py`): PDF / photo / camera input with page picker and crop tool; line splitting into symbols (`support/segmentation.py`); text, math and mixed modes (`support/note_decoder.py`); chalkboard detection; editable results and correction log with CSV export (`support/corrections.py`); handwriting check with legibility verdicts |
| 7 | System tests that drive the real app (`tests/test_chalk_ink_app.py`) and the whole pipeline with stand-in model weights (`tests/test_system_pipeline.py`); found and fixed a text-mode crash (processed arrays were preprocessed twice in `support/recognizer.py`); sample inputs; screenshots |
| 8 | Merged with InkMind (`main.py`); Chalk & Ink section in the README; fixed EMNIST orientation and labels in `training/train_model.py`; demo |

Open points for the team:
- `run_pipeline` currently uses the 5×7 digit-template text prototype. The EMNIST CNN
  (`training/train_model.py`, `support/recognizer.py`) is ready but not yet connected.
- Math mode needs Sonali's checkpoint `models/math_symbol_cnn.pt` locally (not committed).
