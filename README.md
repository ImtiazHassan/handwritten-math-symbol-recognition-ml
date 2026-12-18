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
- Prediction and optional score display, labeled as model confidence for
  trained models and template similarity when the text fallback is active.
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
├── main.py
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
│   └── pipeline.py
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

The text backend uses a locally trained EMNIST Balanced model for isolated
digits, uppercase letters, and the lowercase letters represented as separate
classes in that dataset. Its current held-out test accuracy is **86.74%** on
18,800 EMNIST samples. If its model and label files are missing, it falls back
to simple digit templates. It does not recognize complete words.

## Measured math-model results

The current 92-class math CNN achieved **91.28%** accuracy, **87.18%** macro
F1, and **91.13%** weighted F1 on 8,800 held-out OffHME symbol crops. The
earlier 41-class baseline scored 96.96% accuracy on a smaller label set; these
scores are not directly comparable because the expanded model covers more
classes. Some labels have limited examples, and dataset-split results do not
represent performance on new writers or phone-camera images. See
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

Trained checkpoints are intentionally excluded from version control. Follow
[`data/README.md`](data/README.md) to prepare the math dataset, then run
`python training/train_math_cnn.py` to generate `models/math_symbol_cnn.pt`.
To train the text model, run `python training/train_model.py --variant balanced`
after installing requirements; this downloads EMNIST through TensorFlow
Datasets and writes `models/character_model.keras` plus its label map. Without
a local math checkpoint, the app reports math recognition as unavailable; the
digit-template text fallback remains available.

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

## Backend integration

The UI uses the shared `support.pipeline.run_pipeline` integration when available.
It dynamically adapts to the repository's backend interfaces:

- Text: `support.text_recognizer.predict_character`
- Math: `support.math_recognizer.recognize_math`
- Preprocessing: `support.preprocessing.preprocess_image` when usable

Backend dictionaries can provide `prediction`, `label`, or `text` keys, and
confidence is displayed only when a real value is returned.

## Model limitations

- Text recognition handles one letter or digit at a time; it does not split
  full words into characters.
- The app recognizes isolated characters and symbols, not complete equations.
- Accuracy varies with image quality, cropping, pen thickness, and background
  clutter.
- Math recognition only predicts labels available in the local checkpoint;
  classes with too few training crops are intentionally excluded.
- The EMNIST model is measured on its held-out dataset split, not on camera
  photos or every writer's handwriting.

## Future work

- Evaluate both models on consented handwriting from writers outside the
  training data and report those results separately from dataset test metrics.
- Explore symbol segmentation and equation reconstruction only after the
  isolated-character and isolated-symbol MVP is stable.

## Team contributions

| Member | ID | Role |
|---|---|---|
| Shidratul Muntaha | 2312328042 | Web application and documentation |
| Mohammad Imtiaz Hassan | 2321196642 | Image preprocessing and integration |
| Tamanna Islam Sonali | 2312735042 | Mathematical symbol recognition |
| Ahnaf Akib Ahmed | 2312304642 | Handwritten text recognition |

## Testing

Run the repository test suite:

```bash
python -m pytest -v
```

The test suite does not require the CROHME download or generated model
checkpoints. Unit tests use deterministic model outputs; the local bundled
sample check is skipped when processed OffHME data is unavailable. An
in-process UI test exercises upload and text recognition without starting a
Streamlit server or requiring trained checkpoints.
