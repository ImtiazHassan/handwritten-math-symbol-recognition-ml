# Weekly Progress

## Week 7 — Math symbol recognition (Sonali)

**Updated:** December 18, 2026

| Deliverable | Status |
|---|---|
| CROHME OffHME crop extraction and source-image train/validation/test split | Complete |
| Expanded 92-label math-symbol CNN and inference checkpoint | Complete |
| Training script with optional training-only affine augmentation | Complete |
| Held-out evaluation, per-class metrics, and confusion matrix | Complete |
| Math model report section and reproducible evaluation figures | Complete |
| Shared preprocessing and end-to-end pipeline integration | Complete |
| Programming Hero-inspired responsive Streamlit interface | Complete |
| Evaluation on writers outside OffHME | Remaining; needs new samples and team review |

The expanded math model reached 90.89% validation accuracy, 91.28% held-out test accuracy, and 87.18% test macro F1 on 8,800 symbol crops. The historical 41-label model's earlier results remain documented separately. See [the detailed math model report](math_model_baseline.md) and [dataset instructions](../data/README.md).
