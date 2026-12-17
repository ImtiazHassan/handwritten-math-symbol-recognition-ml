# Datasets

The character trainer downloads EMNIST automatically with TensorFlow Datasets. It does not require a manually downloaded archive.

## CROHME / OffHME math symbols

The math symbol CNN can be trained and evaluated on the **offline CROHME 2023 OffHME** formula images and symbol-level label graphs. The official CROHME 2023 release describes its offline task as PNG formula images with symbol-level ground truth, and says OffHME images are included in the training data.

1. Download `CROHME23.zip` from the [official Zenodo record](https://doi.org/10.5281/zenodo.8428035).
2. Extract the archive under `data/raw/` so the OffHME images and annotations are under `data/raw/TC11_CROHME23/`.
3. From the repository root, run:

   ```powershell
   python training\extract_offhme_symbols.py
   ```

The extraction script creates symbol crops and `metadata.csv` under the gitignored `data/processed/offhme_symbols/` directory. The source data and generated crops are not committed. The project splits by source formula image with seed 445 (8,000 train, 1,000 validation, 1,000 test), avoiding crops from the same formula crossing splits. The expanded CNN uses 41 labels with at least 200 examples each in this release. The exact class order is stored in the checkpoint and listed in [`models/README.md`](../models/README.md).

Please cite the dataset and follow its terms when using it:

> Yejing Xie et al. “ICDAR 2023 CROHME: Competition on Recognition of Handwritten Mathematical Expressions.” *International Conference on Document Analysis and Recognition*, 2023. [Paper DOI](https://doi.org/10.1007/978-3-031-41679-8_33). Dataset: [CROHME 2023 on Zenodo](https://doi.org/10.5281/zenodo.8428035).

The Zenodo record lists **CC BY-NC-SA 3.0 Unported**. This is a non-commercial, share-alike license; review the official terms before redistribution or use outside this coursework.

## Folder-based math datasets

For `training/train_math.py`, a real math-symbol dataset can also use class folders beneath `data/math-symbols/`, such as:

```text
data/math-symbols/+/
data/math-symbols/-/
data/math-symbols/×/
data/math-symbols/÷/
data/math-symbols/=/
```

Supported image types are PNG, JPG, JPEG, and BMP. The trainer accepts an optional `--dataset-dir` argument and reports the actual test accuracy.

Supported image types are PNG, JPG, JPEG, and BMP. The trainer accepts an optional `--dataset-dir` argument and reports the actual test accuracy. Without `--dataset-dir`, it explicitly trains on synthetic font-generated samples, not real handwritten data.
