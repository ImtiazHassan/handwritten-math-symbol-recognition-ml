# External-writer evaluation

Use this protocol to assess the math-symbol classifier on handwriting that was
not used to train or select the model. No external-writer results are currently
available; record results only after collecting and scoring real samples.

## Collect samples

1. Invite writers who did not create the model's training or validation data.
   Explain that samples will be used for a course-project evaluation and get
   their permission before collecting or retaining images.
2. Ask each writer to draw one supported symbol per image on plain paper.
   Capture the symbol clearly, with enough margin to show the full mark and
   without other writing in the crop.
3. Keep the original label for every image and verify it before evaluation.
   Use only labels in the checkpoint; see [`models/README.md`](../models/README.md)
   for the exact 41-label mapping.
4. Save the images locally in a folder beside the manifest. Avoid names,
   signatures, faces, or other identifying information. Do not commit
   participants' images or a manifest that could identify them.

Use [`external_samples_manifest.csv`](external_samples_manifest.csv) as a
header-only template. Add one row per image, with paths relative to the
manifest's folder:

```csv
crop,label
external_samples/sample_001.png,+
external_samples/sample_002.png,\sqrt
```

The rows above illustrate the format only; they are not real samples or
evaluation results.

## Run the evaluation

First ensure the math checkpoint exists at `models/math_symbol_cnn.pt`.
Generate it by following the dataset and training steps in
[`data/README.md`](../data/README.md) and [`models/README.md`](../models/README.md).
Then, from the project root, run:

```powershell
python training\evaluate_math_samples.py --manifest docs\external_samples_manifest.csv --output external_results.json
```

The evaluator checks labels against the checkpoint, preprocesses both dark-on-
light and light-on-dark symbol images, and writes per-sample predictions,
accuracy, per-class precision/recall/F1, macro metrics, and a confusion matrix.
The output JSON may contain local file paths; keep it private if those paths
contain usernames or other identifying details.

## Report responsibly

- Report sample count, number of writers, collection conditions, and the exact
  model/checkpoint used.
- Keep external-writer evaluation separate from the OffHME held-out test
  results. Do not use these samples to tune the model and then report them as
  an untouched test.
- Interpret small samples cautiously. Results from volunteers are not a
  representative measure of general handwriting performance.
- Report the observed metrics, including weak results; do not omit failures or
  describe confidence as accuracy.
