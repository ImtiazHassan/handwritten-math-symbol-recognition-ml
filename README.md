# Handwritten Text and Mathematical Symbol Recognition

A machine learning system that recognizes handwritten English characters and
mathematical symbols from images, with a web app — **Chalk & Ink** — that
helps students read handwriting they struggle with.

**Course:** CSE445 Machine Learning, North South University, Section 7

![Decoding a line from a teacher's notes PDF](docs/screenshots/decode-notes.png)

---

## The problem

Every student has copied something from the board and later could not read
it, or received scanned notes where one symbol decides the whole answer: is
that a `1` or a `7`, a `×` or an `x`? Handwriting also looks very different
from the clean images recognition models learn from: uneven lighting, chalk on
a dark board, ruled paper, different pens and symbols that are not centred.

## Objectives

1. Recognize isolated handwritten **letters and digits** (EMNIST).
2. Recognize isolated handwritten **math symbols** (`+ − × ÷ =`).
3. Standardize any input image into one agreed model format.
4. Give students a simple app that reads notes symbol by symbol, shows how sure
   the model is, and lets them correct mistakes.
5. Evaluate the models on test data never used for training.

## The app: Chalk & Ink

```bash
streamlit run main.py
```

| Tab | Who it is for | What it does |
|---|---|---|
| **Decode notes** | A student who cannot read the teacher's writing | Upload a **PDF of class notes**, a scan, or a **photo of the board** (or take one with the camera). Pick the page, crop the line, choose *Text*, *Math* or *Mixed*, and decode. |
| **Check my handwriting** | A student or teacher who wants to know if their writing is readable | Write one character, photograph it, say what you meant. The app stamps it **CLEAR**, **READABLE** or **TRY AGAIN**, with a tip for look-alike pairs (`1`/`I`, `0`/`O`, `5`/`S`, …) and a running legibility score. |
| **Correction log** | The team (error analysis) | Every confirmed or fixed symbol is logged; shows the most common mix-ups and exports CSV. |
| **How it works** | Everyone | The pipeline, the models, and what the system cannot do yet. |

### Features

- **PDF, photo, scan or camera input**: PDF pages are rendered with pdfium (up
  to 30 pages, 15 MB).
- **Crop tool** to select one line on a busy page, with a live preview.
- **Line splitting**: a line is cut into symbols read left to right. The bars
  of `=` and the dots of `÷`, `i` and `j` stay together, and wide gaps become
  spaces between words.
- **Chalkboard support**: light writing on a dark board is detected and flipped
  automatically.
- **Mixed mode** for lines such as `x + 5 = 10`: each symbol is read by the
  text model; when it is unsure (below 60 %), the math model is asked instead.
- **Confidence on every symbol**: unsure symbols (below 60 %) appear as pink
  sticky notes.
- **Correct mistakes in place**: type a fix, and the decoded line updates and
  can be saved to the log.
- **LaTeX output** for math lines (`7 \times 8 = 5 6`).
- **Processing time** per symbol is shown with every result.
- **Built-in samples** (teacher's notes PDF, chalkboard photo, a student's
  word, one letter), so the app can be tried without a file.

| Fixing a mistake (the unsure `K` is corrected to `L`) | A photo of the chalkboard |
|---|---|
| ![Correcting a symbol](docs/screenshots/correct-mistakes.png) | ![Chalkboard photo](docs/screenshots/chalkboard.png) |

| Check my handwriting | Correction log |
|---|---|
| ![Handwriting check](docs/screenshots/check-handwriting.png) | ![Correction log](docs/screenshots/correction-log.png) |

The screenshots use the real models trained with the scripts in `training/`.
The mistakes they show (`+` read as `t`, `1` as `7`) are genuine model
errors, which is exactly what the correction field is for.

## How it works

```
Upload: photo · scan · PDF page · camera           main.py               (Muntaha)
        │  crop one line
        ▼
segment_line(region)  → symbol crops               support/segmentation.py (Muntaha)
        │  each crop, left to right
        ▼
read_symbol(crop, mode)                            support/note_decoder.py (Muntaha)
        │
        ▼
run_pipeline(image, mode)                          support/pipeline.py      (Imtiaz)
        │
        ▼
preprocess_image(image, size)                      support/preprocessing.py (Imtiaz)
        │  28×28 float32, white ink on black
   ┌────┴─────────────┐
   ▼                  ▼
recognize_text()   recognize_math()
EMNIST model       math symbol model
(Ahnaf)            (Sonali)
   └────┬─────────────┘
        ▼
prediction + confidence → symbol cards · decoded line · LaTeX · correction log
```

The app never loads a model or preprocesses an image for a model itself; it
only calls `run_pipeline()`. Every model receives one agreed format: a NumPy
`float32` array of shape `(size, size)`, values 0–1, white ink (1.0) on a black
background (0.0). Details: [docs/architecture.md](docs/architecture.md).

## Datasets

| Dataset | Used for | Source and license |
|---|---|---|
| **EMNIST** (balanced split, 47 classes) | Text model | [NIST](https://www.nist.gov/itl/products-and-services/emnist-dataset), downloaded automatically by TensorFlow Datasets. NIST data is public domain in the US. |
| **CROHME** (isolated symbols) | Math model | [CROHME](https://www.isical.ac.in/~crohme/), research use. Until the conversion is complete, `training/train_math.py` can train on a documented synthetic, font-generated set (see [data/README.md](data/README.md)). |

Datasets and trained models are **not committed**; see
[data/README.md](data/README.md) and [models/README.md](models/README.md).

## Setup

Requires **Python 3.12** (TensorFlow does not support every newer version yet).

```bash
git clone https://github.com/ImtiazHassan/handwritten-math-symbol-recognition-ml.git
cd handwritten-math-symbol-recognition-ml
py -3.12 -m venv .venv
source .venv/Scripts/activate      # Git Bash on Windows
pip install -r requirements.txt
```

Train the models (writes into `models/`):

```bash
python training/train_model.py --variant balanced --epochs 12   # text model (EMNIST)
python training/train_math.py --epochs 15                       # math symbol model
```

Run the app:

```bash
streamlit run main.py
```

Without trained models the app still opens. Decoding then explains which
model is missing and how to train it.

To regenerate the sample inputs: `python examples/make_samples.py`.

## Running the tests

```bash
python -m pytest -v
```

| Test file | What it checks |
|---|---|
| `tests/test_app.py` | **System tests**: drives the real Streamlit page (decode a PDF page, chalkboard photo, math mode with LaTeX, single-symbol mode, correction log, handwriting check, missing-model message) |
| `tests/test_system_pipeline.py` | **Whole system**: sample PDF and chalkboard photo → crop → split → real `run_pipeline` and preprocessing → both recognizers; checks every model receives the agreed 28×28 format |
| `tests/test_train_model.py` | EMNIST images are transposed, not mirrored, and labels are real characters |
| `tests/test_document_input.py` | PNG/JPEG/PDF loading, transparency, page limit, size limits, damaged files, cropping |
| `tests/test_segmentation.py` | Left-to-right order, `=` and `÷` kept whole, word gaps, noise, chalkboard flip, multi-line warning |
| `tests/test_note_decoder.py` | Text/math/mixed modes, missing-model fallback, LaTeX, verdicts |
| `tests/test_corrections.py`, `tests/test_ui_components.py` | Correction log and CSV; HTML escaping of model output |
| `tests/test_preprocessing.py`, `tests/test_pipeline.py`, `tests/test_*_recognizer.py` | Preprocessing, pipeline and recognizers |

The tests also run automatically on GitHub for every push and pull request.

## Results

Only measured results are reported. Placeholder outputs are never results.

| Model | Test data | Result | Source |
|---|---|---|---|
| Math symbols (`+ − × ÷ =`) | 100 held-out **synthetic** font-generated samples | accuracy 0.96 | [results/math_evaluation.txt](results/math_evaluation.txt) |
| Text (EMNIST balanced) | EMNIST test split | not yet recorded | [results/evaluation.txt](results/evaluation.txt) |

The synthetic math result shows the training pipeline works; it is **not** a
measure of accuracy on real handwriting. The demo samples in
`examples/samples/` are synthetic as well and are never used for training or
evaluation.

## Repository structure

```
├── main.py              # Streamlit app "Chalk & Ink"  →  streamlit run main.py
├── requirements.txt     # Python dependencies (Python 3.12)
├── plan.md              # 8-week project plan and responsibilities
├── .streamlit/          # App theme and upload limit
├── styles/              # App stylesheet (notebook & chalkboard look)
├── support/             # Project modules
│   ├── preprocessing.py     # image → agreed model format
│   ├── pipeline.py          # run_pipeline(image, mode)
│   ├── text_recognizer.py   # EMNIST letters and digits
│   ├── math_recognizer.py   # math symbols
│   ├── document_input.py    # PDF / photo loading and cropping (app)
│   ├── segmentation.py      # split a line into symbols (app)
│   ├── note_decoder.py      # modes, decoded line, LaTeX, verdicts (app)
│   ├── corrections.py       # correction log and CSV export (app)
│   └── ui_components.py     # HTML pieces for the app
├── tests/               # Automated tests (pytest), including app system tests
├── training/            # Model training scripts
├── data/                # Dataset instructions (datasets are not committed)
├── models/              # Model instructions (model files are not committed)
├── examples/            # Sample inputs (examples/samples/) and recorded results
├── docs/                # Architecture, progress, screenshots
├── others/              # Reports, presentations and demo video
└── .github/workflows/   # Runs the tests automatically on every push
```

## Limitations

- One line at a time: the user crops each line.
- No 2-D layout: fractions, powers, roots and matrices are out of scope.
- Touching (cursive) letters are read as one symbol.
- The math model covers `+ − × ÷ =` only.
- Mixed mode is a rule, not a trained classifier. A math symbol that looks like
  a letter (`+` and `t`, `×` and `x`) can be read as the letter; use *Math*
  mode or the correction field for those.
- Confidence is the model's softmax score, not a guarantee.

## Future work

- Automatic line detection for whole pages.
- More math symbols from CROHME (`√`, `∫`, brackets) and layout for powers and fractions.
- Use the correction log as extra training data from real users.
- Word-level recognition for joined-up handwriting.

## Team

| Member | ID | Role | Main files |
|---|---|---|---|
| Shidratul Muntaha | 2312328042 | Web application, testing and documentation | `main.py`, `support/document_input.py`, `support/segmentation.py`, `support/note_decoder.py`, `support/corrections.py`, `support/ui_components.py`, `tests/test_app.py`, `README.md` |
| Mohammad Imtiaz Hassan | 2321196642 | Image preprocessing and integration | `support/preprocessing.py`, `support/pipeline.py` |
| Tamanna Islam Sonali | 2312735042 | Mathematical symbol recognition | `support/math_recognizer.py`, `training/train_math.py` |
| Ahnaf Akib Ahmed | 2312304642 | Handwritten text recognition | `support/text_recognizer.py`, `training/train_model.py` |

## Documents

- [Project plan](plan.md)
- [Architecture and interfaces](docs/architecture.md)
- [Weekly progress](docs/weekly-progress.md)
- Reports and presentations: [`others/`](others/)

## References

- G. Cohen, S. Afshar, J. Tapson, and A. van Schaik, "EMNIST: Extending MNIST to
  handwritten letters," *IJCNN*, 2017.
- M. Mahdavi et al., "ICDAR 2019 CROHME + TFD: Competition on recognition of
  handwritten mathematical expressions and typeset formula detection," *ICDAR*, 2019.
- Streamlit (app framework) and pypdfium2 (PDF rendering).
- AI tools (ChatGPT, Claude) were used for project planning, explanations,
  code review and documentation drafting.
