# InkMind AI

## Handwritten Text and Mathematical Symbol Recognition

InkMind AI is a Streamlit application for recognizing isolated handwritten
characters and mathematical symbols. It is developed as the NSU CSE445
Machine Learning project by a four-member team.

## Project overview

The application provides a modern upload workflow, image preview,
grayscale and threshold previews, recognition mode selection, real backend
integration, and clear result/error states. It is intended to make the ML
pipeline easy to demonstrate and use locally.

## Architecture

```text
Streamlit upload and mode selection
            │
            ├── preprocessing preview (original, grayscale, threshold, model input)
            │
            └── support.pipeline.run_pipeline(image, mode)
                         │
                         ├── support.preprocessing.preprocess_image
                         ├── support.text_recognizer.predict_character
                         └── support.math_recognizer.recognize_math
                                      │
                                      └── prediction and available score
```

The app sends the original image and selected mode through the shared pipeline.
It presents processed views alongside the result and reports backend/model
errors instead of substituting a mock prediction.

## Objectives

- Standardize uploaded handwritten images.
- Recognize handwritten text characters with the text backend.
- Recognize isolated mathematical symbols with the trained math backend.
- Present original and preprocessed images.
- Provide honest loading, missing-model, validation, and result states.

## Features

- Professional responsive Streamlit dashboard.
- Original dark-purple, neon-accent visual design inspired by modern learning
  platforms.
- PNG, JPG, and JPEG upload support.
- Image dimensions and 10 MB file-size validation.
- Text and mathematical-symbol recognition modes.
- One-click demo from an extracted OffHME sample, when local processed data is available.
- Grayscale, threshold, and processed-image previews.
- Loading indicator and graceful backend errors.
- Prediction and optional score display, labeled as model confidence when a
  trained model answers, and as template similarity for the digit-template
  fallback.
- Copy, clear, and upload-another-image actions.
- Instructions and team/about sections.

## Technology stack

- Python
- Streamlit
- Pillow
- OpenCV
- NumPy
- PyTorch

## Project structure

```text
.
├── main.py              # InkMind (main app)
├── app.py               # InkMind module used by tests/test_app.py
├── chalk_ink.py         # Chalk & Ink notes decoder  →  python chalk_ink.py
├── plan.md
├── README.md
├── requirements.txt
├── .gitignore
├── .github/
│   └── workflows/
│       └── tests.yml
├── support/
│   ├── preprocessing.py
│   ├── text_recognizer.py
│   ├── math_recognizer.py
│   ├── pipeline.py
│   ├── document_input.py    # Chalk & Ink: PDF / photo loading and cropping
│   ├── segmentation.py      # Chalk & Ink: split a line into symbols
│   ├── note_decoder.py      # Chalk & Ink: modes, decoded line, LaTeX, verdicts
│   ├── corrections.py       # Chalk & Ink: correction log and CSV export
│   └── ui_components.py     # Chalk & Ink: HTML pieces
├── models/
│   └── README.md
├── data/
│   └── README.md
├── tests/
├── docs/
│   ├── math_model_baseline.md
│   ├── architecture.md
│   ├── weekly-progress.md
│   └── screenshots/
├── examples/
└── others/
```

## Dataset information

The math model uses symbol crops from the offline CROHME 2023 OffHME dataset.
The source-formula split is train/validation/test, so crops from a formula
image cannot leak across splits. Dataset download instructions, citation, and
the listed non-commercial share-alike license are documented in
[`data/README.md`](data/README.md).

The text backend uses the EMNIST CNN (letters and digits) when
`models/character_model.keras` and `models/character_labels.json` are present
(train them with `python training/train_model.py --variant balanced --epochs 12`).
Without those files it falls back to the dependency-free digit-template
prototype, which only knows the digits 0–9. It does not recognize complete words.

## Measured text-model results

Trained for 12 epochs with `training/train_model.py --variant balanced`, the
47-class EMNIST CNN reached **86.16%** accuracy and **85.91%** weighted F1 on
the 18,800-image EMNIST balanced test split (see
[`results/evaluation.txt`](results/evaluation.txt) and the
[confusion matrix](results/character_confusion_matrix.png)). Some of its classes are
genuinely ambiguous in handwriting (`O`/`0`, `1`/`l`/`I`, `2`/`Z`, `5`/`S`).
The model file is not committed (`models/` is git-ignored), so each machine
trains it once with the command above (about 15 minutes on a laptop CPU).

## Measured math-model results

On the held-out OffHME test split, the 41-class CNN achieved **96.96%**
accuracy, **96.34%** macro F1, and **96.96%** weighted F1 on 6,710 isolated
symbol crops. These are dataset-split results, not a claim of accuracy on new
writers or phone-camera images. Per-class metrics, error analysis, and
reproduction steps are in [`docs/math_model_baseline.md`](docs/math_model_baseline.md).

External-writer evaluation is still pending real samples and participant
permission. See the [external-writer evaluation protocol](docs/external-writer-evaluation.md)
for safe collection, scoring, and reporting instructions.

## Installation

Requires Python 3.12 and Streamlit 1.52 or newer.

```bash
python -m venv venv
```

Activate on Windows:

```bash
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Prepare the math model

The trained checkpoint is intentionally excluded from version control, so a
fresh clone needs the CROHME data and a locally generated checkpoint before
math recognition is available. Follow [`data/README.md`](data/README.md) for
dataset acquisition and model preparation. The checkpoint must be saved as
`models/math_symbol_cnn.pt`. Without that file, the app reports that the math
model is missing; the text prototype remains available.

## Run the application

Run this command from the project root:

```bash
streamlit run main.py
```

Open the local URL printed by Streamlit, normally
`http://localhost:8501`.

## How to use

1. Upload a clear, isolated handwritten image.
2. Choose **Handwritten Text** or **Mathematical Symbol**.
3. Select **Recognize Handwriting**.
4. Review the prediction, confidence when supplied, original image, and
   processed preview.
5. Copy or clear the result, or upload another image.

Use a plain background and good lighting. Center one character or symbol
in the frame for the most reliable result.

## Second app: Chalk & Ink (notes decoder)

`chalk_ink.py` is a second Streamlit app by Muntaha, built for one situation:
a student who cannot read the teacher's handwriting on the board or in shared
notes. It uses the same `run_pipeline` as InkMind and adds line reading,
PDF input and corrections on top.

```bash
python chalk_ink.py
```

This starts it with its own light "notebook and chalkboard" theme, because
`.streamlit/config.toml` holds InkMind's dark theme. (`streamlit run chalk_ink.py`
also works, but with the dark theme.)

| Tab | What it does |
|---|---|
| **Decode notes** | Upload a **PDF of class notes**, a scan, a **photo of the board** or take a camera photo. Pick the page, crop one line, choose *Text*, *Math* or *Mixed*, and decode it symbol by symbol. |
| **Check my handwriting** | Write one character, photograph it, say what you meant. The app stamps it **CLEAR**, **READABLE** or **TRY AGAIN**, with tips for look-alike pairs (`1`/`I`, `0`/`O`, `5`/`S`, …) and a legibility score. |
| **Correction log** | Every confirmed or fixed symbol is logged, with the most common mix-ups and a CSV export. |
| **How it works** | The pipeline, the models and the limits. |

Features:

- **PDF input**: pages are rendered with pdfium (up to 30 pages, 15 MB).
- **Line splitting** (`support/segmentation.py`): a cropped line is cut into
  symbols read left to right. The bars of `=` and the dots of `÷`, `i` and `j`
  stay together, and wide gaps become spaces between words.
- **Chalkboard support**: light writing on a dark board is detected and flipped.
- **Modes** (`support/note_decoder.py`): *Math* uses Sonali's CROHME model
  (digits, `+ − = x`, brackets, `√ α θ π`, …); *Text* uses the text recognizer;
  *Mixed* reads with the text recognizer first and asks the math model when
  the text answer is unsure (below 60 %).
- **Confidence on every symbol**: unsure symbols are shown as pink sticky notes.
- **Correct mistakes in place**: type a fix; the decoded line and LaTeX update,
  and fixes go to the correction log (`support/corrections.py`).
- **Built-in samples** (`examples/samples/`): a teacher's notes PDF, a
  chalkboard photo, a student's word and one letter. They are synthetic
  (drawn in a handwriting-style font) and used for demos only, never for
  training or evaluation.

| Decoding a line from a teacher's notes PDF | Fixing a mistake |
|---|---|
| ![Decode notes](docs/screenshots/decode-notes.png) | ![Correcting a symbol](docs/screenshots/correct-mistakes.png) |

| Chalkboard photo | Check my handwriting | Correction log |
|---|---|---|
| ![Chalkboard](docs/screenshots/chalkboard.png) | ![Handwriting check](docs/screenshots/check-handwriting.png) | ![Correction log](docs/screenshots/correction-log.png) |

The Chalk & Ink screenshots were taken before the InkMind merge, when the
pipeline used an EMNIST CNN trained with `training/train_model.py` and a
synthetic-font math model. With the 12-epoch EMNIST model and the CROHME
math checkpoint, the predictions differ slightly. The mistakes visible in
the screenshots (`+` read as `t`, `1` as `7`) were genuine model errors.

Chalk & Ink limits: one line at a time; no fractions, powers or other 2-D
layouts; touching (cursive) letters are read as one symbol.

## Backend integration

The UI uses the shared `support.pipeline.run_pipeline` integration when available.
It dynamically adapts to the repository's backend interfaces:

- Text: `support.text_recognizer.predict_character`
- Math: `support.math_recognizer.recognize_math`
- Preprocessing: `support.preprocessing.preprocess_image` when usable

Backend dictionaries can provide `prediction`, `label`, or `text` keys, and
confidence is displayed only when a real value is returned.

## Model limitations

- Without the trained EMNIST model files, text mode falls back to the
  digit-template prototype (digits only).
- The app recognizes isolated characters and symbols, not complete equations.
- Accuracy varies with image quality, cropping, pen thickness, and background
  clutter.
- The math model only predicts labels available in its checkpoint.
- The backend must expose a valid model or model file for real predictions.

## Future work

- Evaluate the EMNIST character model on handwriting from writers outside
  EMNIST, and fine-tune it on lined-paper photos.
- Collect consented handwriting from writers outside the training data and
  report external-writer results separately from OffHME test metrics.
- Explore symbol segmentation and equation reconstruction only after the
  isolated-character and isolated-symbol MVP is stable.

## Team contributions

| Member | ID | Role |
|---|---|---|
| Shidratul Muntaha | 2312328042 | Web application and documentation; Chalk & Ink app (`chalk_ink.py`), system tests |
| Mohammad Imtiaz Hassan | 2321196642 | Image preprocessing and integration |
| Tamanna Islam Sonali | 2312735042 | Mathematical symbol recognition |
| Ahnaf Akib Ahmed | 2312304642 | Handwritten text recognition |

## Testing

Run the repository test suite:

```bash
python -m pytest -v
```

The test suite does not require the CROHME download or generated model
checkpoint. Unit tests use deterministic model outputs; the local bundled
sample check is skipped when processed OffHME data is unavailable. An
in-process UI test exercises upload and text recognition without starting a
Streamlit server or requiring the math checkpoint.

Chalk & Ink tests:

| Test file | What it checks |
|---|---|
| `tests/test_chalk_ink_app.py` | **System tests** that drive the real Chalk & Ink page: decode a PDF page, chalkboard photo, math mode with LaTeX, single-symbol mode, correction log, handwriting check, missing-model message |
| `tests/test_system_pipeline.py` | **Whole system**: sample PDF and chalkboard photo → crop → split → real `run_pipeline` and preprocessing → recognizers; every model receives the agreed 28×28 format |
| `tests/test_document_input.py`, `tests/test_segmentation.py`, `tests/test_note_decoder.py`, `tests/test_corrections.py`, `tests/test_ui_components.py` | PDF/image loading, line splitting, modes and LaTeX, correction log, HTML escaping |
| `tests/test_train_model.py` | EMNIST images are transposed, not mirrored, and labels are real characters |
