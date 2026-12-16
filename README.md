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
- One-click demo from an included OffHME symbol sample.
- Grayscale, threshold, and processed-image previews.
- Loading indicator and graceful backend errors.
- Prediction and optional confidence display.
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
├── tests/
├── training/
├── README.md
└── requirements.txt
```

## Dataset information

The text recognizer currently uses a dependency-free digit-template prototype.
The mathematical-symbol recognizer uses the prepared OffHME symbol dataset
and a trained PyTorch CNN. Dataset extraction and evaluation tools are in
`training/`. Raw and processed data organization is documented in `data/`.

## Installation

Requires Python 3.12.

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

The UI dynamically adapts to the repository's backend interfaces:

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
