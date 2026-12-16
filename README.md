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
- Prediction and optional score display, labeled as model confidence for math
  and template similarity for the digit-template text prototype.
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
├── app.py
├── .streamlit/
│   └── config.toml
├── styles/
│   └── style.css
├── assets/
│   └── logo.png
├── screenshots/
├── support/
│   ├── preprocessing.py
│   ├── text_recognizer.py
│   ├── math_recognizer.py
│   └── pipeline.py
├── src/
│   ├── preprocessing.py
│   ├── recognizer.py
│   └── math_recognizer.py
├── models/
│   └── math_symbol_cnn.pt
├── data/
│   └── README.md
├── tests/
├── training/
├── docs/
│   ├── math_model_baseline.md
│   └── screenshots/
│       └── inkmind-math-demo.png
├── README.md
└── requirements.txt
```

## Dataset information

The math model uses symbol crops from the offline CROHME 2023 OffHME dataset.
The source-formula split is train/validation/test, so crops from a formula
image cannot leak across splits. Dataset download instructions, citation, and
the listed non-commercial share-alike license are documented in
[`data/README.md`](data/README.md).

The text backend is currently a dependency-free digit-template prototype;
it is not a trained EMNIST model and it does not recognize complete words.
The app's text predictions should therefore be treated as a demonstration of
the integration path, not as measured ML performance.

## Measured math-model results

On the held-out OffHME test split, the 41-class CNN achieved **96.96%**
accuracy, **96.34%** macro F1, and **96.96%** weighted F1 on 6,710 isolated
symbol crops. These are dataset-split results, not a claim of accuracy on new
writers or phone-camera images. Per-class metrics, error analysis, and
reproduction steps are in [`docs/math_model_baseline.md`](docs/math_model_baseline.md).

External-writer evaluation is still pending real samples and participant
permission. See the [external-writer evaluation protocol](docs/external-writer-evaluation.md)
for safe collection, scoring, and reporting instructions.

## App screenshot

The screenshot shows the real bundled math sample after recognition. The
prediction and confidence come from the local model; they are not hardcoded.

![InkMind AI math recognition demo](docs/screenshots/inkmind-math-demo.png)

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
math recognition is available. Follow [`data/README.md`](data/README.md) to
download the dataset, then run these commands from the project root:

```powershell
python training\extract_offhme_symbols.py
python training\train_math_cnn.py --epochs 15 --patience 4 --augment
```

The training script writes `models/math_symbol_cnn.pt`. Without that file, the
app will report that the math model is missing; the text prototype remains
available.

## Run the application

Run this command from the project root:

```bash
streamlit run app.py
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

It also checks for optional `src.recognizer.predict_character`,
`src.math_recognizer.predict_symbol`, and `src.preprocessing.preprocess_image`
interfaces. Backend dictionaries can provide `prediction`, `label`, or `text`
keys, and confidence is displayed only when a real value is returned.

## Model limitations

- The current text recognizer is a digit-template prototype, not a trained
  handwritten-word model.
- The app recognizes isolated characters and symbols, not complete equations.
- Accuracy varies with image quality, cropping, pen thickness, and background
  clutter.
- The math model only predicts labels available in its checkpoint.
- The backend must expose a valid model or model file for real predictions.

## Future work

- Replace the digit-template text prototype with an EMNIST-trained character
  model and evaluate it on a separate held-out set.
- Collect consented handwriting from writers outside the training data and
  report external-writer results separately from OffHME test metrics.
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
checkpoint. Unit tests use deterministic model outputs; the local bundled
sample check is skipped when processed OffHME data is unavailable. An
in-process UI test exercises upload and text recognition without starting a
Streamlit server or requiring the math checkpoint.
