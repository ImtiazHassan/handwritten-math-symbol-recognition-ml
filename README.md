# InkMind AI

## Handwritten English, Characters, and Mathematical Symbols

InkMind AI is a Streamlit application for recognizing handwritten English
sentence lines, isolated characters, and mathematical symbols. It is developed as the NSU CSE445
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
            ├── English sentence → support.sentence_recognizer (TrOCR, full line)
            └── isolated character/symbol → support.pipeline.run_pipeline
                                             ├── support.text_recognizer
                                             └── support.math_recognizer
```

Sentence mode preserves the uploaded line and runs TrOCR; character and math
modes use the shared single-symbol pipeline. It presents previews alongside
results and reports backend/model errors instead of substituting mock output.

## Objectives

- Standardize uploaded handwritten images.
- Recognize handwritten text characters with the text backend.
- Transcribe one handwritten English sentence line with TrOCR.
- Recognize isolated mathematical symbols with the trained math backend.
- Present original and preprocessed images.
- Provide honest loading, missing-model, validation, and result states.

## Features

- Professional responsive Streamlit dashboard.
- Original dark-purple, neon-accent visual design inspired by modern learning
  platforms.
- PNG, JPG, and JPEG upload support, or **draw** a character directly in the
  app (mouse, finger or stylus) — drawings go through the same pipeline.
- Image dimensions and 10 MB file-size validation.
- Character, English sentence, and mathematical-symbol recognition modes.
- Full-line English sentence recognition in InkMind using pretrained TrOCR
  (downloaded once, then run locally).
- One-click demo from an extracted OffHME sample, when local processed data is available.
- Grayscale, threshold, and processed-image previews.
- Loading indicator and graceful backend errors.
- Model confidence for the character and symbol modes. Sentence outputs have
  no calibrated confidence and remain editable for review.
- Copy, clear, and upload-another-image actions.
- Instructions and team/about sections.

## Technology stack

- Python
- Streamlit
- Pillow
- OpenCV
- NumPy
- PyTorch
- Transformers (TrOCR)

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

The text model uses **EMNIST Balanced** (47 classes: digits, capital letters
and the lowercase letters a b d e f g h n q r t), downloaded from NIST.

**Both models are trained on images that went through the app's own
`support/preprocessing.py`**, so an uploaded photo or a drawing reaches the
model looking exactly like the training data (same threshold, centring,
4-pixel border, and a minimum stroke width of 3.5 px, measured from EMNIST).
Phone photos get extra steps first: they are shrunk to 600 px, shadows and
uneven light are removed (the local paper colour is estimated with a large
median filter and ink is measured against it), and dust or the table edge
at the photo border is ignored. On the 8,748-symbol math test set this photo
handling leaves the accuracy unchanged (90.88%).

## Measured results

Test sets were never used for training or for choosing the model.

| Model | Data | Classes | Test images | Test accuracy | Macro F1 |
|---|---|---|---|---|---|
| Text CNN (`models/text_emnist_cnn.pt`) | EMNIST Balanced, official test split | 47 | 18,800 | **89.41%** | 0.891 |
| Math CNN (`models/math_symbol_cnn.pt`) | CROHME 2023 OffHME, split by formula (seed 445) | 90 | 8,651 | **90.88%** | 0.867 |

- Text: the most common errors are shapes that look the same in isolation:
  `L`→`1` (EMNIST's `L` class includes lowercase `l`), `O`→`0`, `F`→`f`, `I`→`1`, `q`→`9`.
- Math: counting look-alike pairs (`p`/`P`, `1`/`|`, `s`/`S`, `c`/`C`, `x`/`X`) as
  correct gives **95.6%**. On the 41 labels of the earlier model the new model
  scores 92.6% (the earlier 41-class model: 96.96%) because it must also tell
  those labels apart from 49 more classes, such as `×`, `∑`, `≤`, `∞`, `±`, `∫`,
  `{ }`, Greek and Latin letters.
- `×` is weak (F1 0.07): OffHME has 3,399 letter `x` but only 256 `×`, and they
  look almost identical without context.
- An earlier TensorFlow/Keras EMNIST model (`training/train_model.py`) reached
  86.16% on the same test split ([`results/evaluation.txt`](results/evaluation.txt));
  the app uses the PyTorch model above, which scores higher.
- Full numbers: [`results/text_model_evaluation.json`](results/text_model_evaluation.json),
  [`results/math_model_evaluation.json`](results/math_model_evaluation.json).

These are dataset-split results, not a claim of accuracy on new writers or
phone-camera images. The earlier 41-class math model's report is kept in
[`docs/math_model_baseline.md`](docs/math_model_baseline.md).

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
model is missing.

The text model is made the same way (`python training/train_text_cnn.py`,
EMNIST download described in [`data/README.md`](data/README.md)) and saved as
`models/text_emnist_cnn.pt`. Both `.pt` files are small (3.3 MB together) and
are committed, so a fresh clone can run the app without training.

| Training script | Time on a 6-core laptop CPU |
|---|---|
| `training/train_text_cnn.py` (12 epochs) | about 60 minutes |
| `training/train_math_symbols.py` (15 epochs) | about 25 minutes |

## Run the application

Run this command from the project root:

```bash
streamlit run main.py
```

Open the local URL printed by Streamlit, normally
`http://localhost:8501`.

## How to use

1. In InkMind, upload one handwritten image.
2. Choose **English Sentence** for one complete line, **Handwritten Text** for
   one character, or **Mathematical Symbol** for one math symbol.
3. Select **Recognize Handwriting**.
4. Review the prediction and original/image previews. Sentence results can be
   edited and downloaded before copying.
5. Copy or clear the result, or upload another image.

Use a plain background and good lighting. TrOCR is a line-level recognizer,
fine-tuned on the IAM handwriting dataset; it downloads pretrained weights on
first use and runs locally afterward. This project has not measured sentence
accuracy on its own writers or samples. Outputs are not guaranteed, especially
for faint, overlapping, or unfamiliar handwriting, so review the editable
transcription before copying.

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
synthetic-font math model. With the current EMNIST text model and the
CROHME math checkpoint, the predictions differ. The mistakes visible in
the screenshots (`+` read as `t`, `1` as `7`) were genuine model errors.

Chalk & Ink limits: one line at a time; no fractions, powers or other 2-D
layouts; touching (cursive) letters are read as one symbol.

## Backend integration

The UI uses the shared `support.pipeline.run_pipeline` integration when available.
It dynamically adapts to the repository's backend interfaces:

- Text: `support.text_recognizer.recognize_text`
- Math: `support.math_recognizer.recognize_math`
- Preprocessing: `support.preprocessing.preprocess_image` when usable

Backend dictionaries can provide `prediction`, `label`, or `text` keys, and
confidence is displayed only when a real value is returned.

## Model limitations

- The EMNIST text model reads single characters, not whole words, and only the
  47 EMNIST Balanced classes. English sentence mode uses TrOCR on one line;
  performance varies by writer and image quality, and no project-specific
  sentence accuracy result is available yet.
- The app recognizes isolated characters and symbols, not complete equations.
- Symbols outside the 90 math classes cannot be predicted; the model answers
  with the closest known shape (e.g. `ρ` → `P`, `ω` → `∞`). `ρ`, `ω` and `÷`
  have too few examples in OffHME to train on.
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
