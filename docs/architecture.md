# Architecture

Owner: Imtiaz (preprocessing and integration). Agreed by the team on Oct 23, 2026.

## Data flow

```
User uploads an image (main.py, Streamlit)          ← Muntaha
        │  raw image (file path, uploaded file, or PIL image)
        ▼
run_pipeline(image, mode)                            ← Imtiaz, support/pipeline.py
        │
        ├── text: predict_character(image)           ← Ahnaf, support/text_recognizer.py
        │      ├── trained EMNIST model:
        │      │      preprocess_image(image, 28)
        │      │      predict_character(array)        ← support/recognizer.py
        │      └── digit templates if model files are absent
        │
        └── math: preprocess_image(image, 28)         ← Imtiaz, support/preprocessing.py
               recognize_math(array)                  ← Sonali, OffHME CNN
        │
        ▼
{"text" or "label": str, "confidence": float}  →  shown in the app

InkMind English sentence mode:
one uploaded line → support.sentence_recognizer.recognize_sentence
                 → pretrained TrOCR sequence generation → editable transcription
```

Sentence mode is separate from the shared single-symbol pipeline: it uses the
uploaded line image directly instead of segmenting it into EMNIST characters.
The pretrained IAM-fine-tuned model is downloaded and cached on first use, then
inference is local. Its generated text has no calibrated sentence-level
confidence, and the project has no independent sentence-level accuracy result.

The app passes the raw image to `run_pipeline`. Math mode preprocesses it in
the pipeline. Text mode delegates preprocessing to the trained character
backend; if that model is missing, the digit-template fallback accepts the raw
image directly.

## Model input format

Neural models receive:

| Property | Value | Why |
|---|---|---|
| Type | NumPy array | Models work with numbers. PyTorch converts NumPy with `torch.from_numpy`, and scikit-learn baselines use NumPy directly. |
| Shape | `(size, size)` — one grayscale channel | Colour adds no information for handwriting; one value per pixel is enough. |
| Dtype | `float32` | The default number type in PyTorch. |
| Value range | `0.0` to `1.0` | Neural networks train more smoothly on small input values than on 0–255. |
| Colours | Ink = `1.0` (white), background = `0.0` (black) | Training and inference use the same polarity. A blank image is all zeros. |
| Position | Character centred, padded to a square, 10% crop margin | Matches the OffHME training crops and reduces size mismatch. |

A normal photo (dark pen on white paper) is therefore normalized to white ink
on a black background by `preprocess_image`. Tiny disconnected image noise is
filtered when determining the character bounds.

## Function interfaces

| Function | File | Input | Output |
|---|---|---|---|
| `preprocess_image(image, size)` | `support/preprocessing.py` | raw image, target size (int) | array in the agreed format, shape `(size, size)` |
| `predict_character(image)` | `support/text_recognizer.py` | raw image for trained-model path; fallback supports image/template inputs | character and model confidence or template similarity |
| `recognize_math(image)` | `support/math_recognizer.py` | processed array | `{"label": str, "confidence": float}` |
| `run_pipeline(image, mode)` | `support/pipeline.py` | raw image, `"text"` or `"math"` | the recognizer's dictionary; `ValueError` for an unknown mode |

Text mode uses EMNIST Balanced (47 labels: digits, uppercase letters, and
dataset-distinct lowercase letters) when both local model files are present.
Otherwise it reports digit-template similarity. Math mode predicts the labels
stored in its local checkpoint; the current trainer selects labels with at
least 100 OffHME training crops. Model scores are softmax outputs, not
calibrated probabilities, and both checkpoints are excluded from version
control.

## What each member needs to know

| Member | Responsibility under this format |
|---|---|
| **Imtiaz** | `preprocess_image` returns exactly the agreed format: grayscale, threshold, crop to ink, pad to square, resize, invert if needed, scale to 0–1. Validates input and raises clear errors. |
| **Ahnaf** | `predict_character` uses the locally trained EMNIST model or clearly falls back to digit templates when model files are absent. |
| **Sonali** | The math CNN uses the class list stored in its checkpoint; train it from normalized OffHME crops and report held-out metrics separately from camera-photo performance. |
| **Muntaha** | Pass the uploaded image straight to `run_pipeline(image, mode)`. Do not preprocess in the app. Display the returned dictionary. |

## Changing this format

This format is a contract between four modules. Any change must be agreed by
the whole team and updated in this file first.
