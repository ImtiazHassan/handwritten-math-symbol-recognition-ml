# Examples

Place sample images and recognition results in this directory.

The initial text-recognition baseline is recorded in
[text_recognition_results.json](./text_recognition_results.json). It evaluates
five isolated 5-by-7 character samples and reports 100% accuracy on that
small, reproducible sample set. The result is a smoke-test baseline, not a
benchmark for unconstrained handwriting.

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
