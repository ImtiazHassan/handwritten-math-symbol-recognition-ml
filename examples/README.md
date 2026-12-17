# Examples

Place sample images and recognition results in this directory.

The initial text-recognition baseline is recorded in
[text_recognition_results.json](./text_recognition_results.json). It evaluates
six isolated character samples and reports 100% accuracy on that
small, reproducible sample set. The automated tests also pass a padded
grayscale image to the same `predict(image)` function. The result is a
smoke-test baseline, not a benchmark for unconstrained handwriting.
