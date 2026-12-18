# Examples

Place sample images and recognition results in this directory.

The initial text-recognition baseline is recorded in
[text_recognition_results.json](./text_recognition_results.json). It evaluates
six isolated character samples and reports 100% accuracy on that
small, reproducible sample set. The automated tests also pass a padded
grayscale image to the same `predict(image)` function. The result is a
smoke-test baseline, not a benchmark for unconstrained handwriting.

## App samples (`samples/`)

Inputs for the app's **Try a sample** option, so the app can be tried without
a photo. Regenerate them with `python examples/make_samples.py`.

| File | Shows | Used in |
|---|---|---|
| `teacher_notes.pdf` | Two pages of class notes: `x + 5 = 10`, `y = 2 × 3`, `HELLO`, `12 ÷ 4 = 3`, `CSE 445` | Decode notes (PDF input, page picker, crop) |
| `board_photo.jpg` | `7 × 8 = 56` in chalk on a green board | Decode notes (chalkboard detection) |
| `student_word.png` | `HELLO` on ruled paper | Decode notes (word, text mode) |
| `check_letter_A.png` | One letter `A` in blue pen | Check my handwriting |

These samples are **synthetic**: each character is drawn separately in a
handwriting-style font with random size, rotation and baseline jitter. They are
demo inputs only. They are never used to train or evaluate a model, and the
predictions on them are not reported as results.

## Preprocessing before/after

![Preprocessing before and after](./preprocessing/before_after.png)

Each row shows one image going through `preprocess_image`:
1. **Raw input** as uploaded.
2. **Ink found** by the automatic (Otsu) threshold. The chosen threshold is printed below.
3. **Model input**: the 28x28 array the recognizers receive (white ink on
   black, centred, 4-pixel empty border).

The rows marked *synthetic* are drawn by the script to show the hard cases:
an off-centre character, faint pencil, a dim photo, light ink on a dark
background, and a wide symbol. They are not real handwriting.

To regenerate the figure, run this from the project folder:

```
python examples/preprocessing_demo.py
```

To include your own handwriting, put photos (one character or symbol each,
`.png` or `.jpg`) in `examples/inputs/` and run the script again. They appear
above the synthetic rows.
