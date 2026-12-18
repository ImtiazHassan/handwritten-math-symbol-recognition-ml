# Weekly Progress

Track project progress and milestones in this document.

## Muntaha — application, testing and documentation

| Week | Done |
|---|---|
| 1 | Streamlit skeleton: upload, preview, mode selection; first README |
| 2–3 | App shows predictions and readable error messages; connected to the shared `run_pipeline` |
| 4 | Output display, correction field, LaTeX rendering |
| 5–6 | **Chalk & Ink** app: PDF / photo / camera input with page picker and crop tool; line splitting into symbols (`support/segmentation.py`); text, math and mixed modes (`support/note_decoder.py`); chalkboard detection; editable results and correction log with CSV export (`support/corrections.py`); handwriting check with legibility verdicts |
| 7 | System tests that drive the real app (`tests/test_app.py`) and the whole pipeline with stand-in model weights (`tests/test_system_pipeline.py`); found and fixed a text-mode crash (processed arrays were preprocessed twice in `support/recognizer.py`); sample inputs; screenshots |
| 8 | README rewritten (features, setup, tests, results, limitations, team); demo |

Open points for the team:
- Text mode needs the trained EMNIST model in `models/` (see `models/README.md`).
- The math model is still trained on the synthetic set; real CROHME symbols are pending.
