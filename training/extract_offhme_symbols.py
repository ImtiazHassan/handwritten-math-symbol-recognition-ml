"""Extract labeled, normalized symbol crops from the OffHME training set.

The source formula image is the split unit so crops from one formula cannot
leak across train, validation, and test. Generated data is written below the
gitignored data/ directory.
"""

from __future__ import annotations

import csv
import random
from collections import Counter
from pathlib import Path

from PIL import Image, ImageOps


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ROOT = PROJECT_ROOT / "data/raw/TC11_CROHME23"
IMAGE_DIR = ROOT / "IMG/train/OffHME"
ANNOTATION_DIR = ROOT / "SymLG/train/OffHME"
OUTPUT_DIR = PROJECT_ROOT / "data/processed/offhme_symbols"
CROP_DIR = OUTPUT_DIR / "images"
SEED = 445
INPUT_SIZE = 28
CONTENT_SIZE = 24
PADDING_FRACTION = 0.10


def parse_annotation(path: Path) -> tuple[dict[str, str], list[tuple[str, float, float, float, float]]]:
    """Return object ID -> label and bounding boxes from one .lg file."""
    labels: dict[str, str] = {}
    boxes: list[tuple[str, float, float, float, float]] = []
    for raw_line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        parts = [part.strip() for part in raw_line.split(",")]
        if len(parts) >= 5 and parts[0] == "O":
            labels[parts[1]] = parts[2]
        elif len(parts) >= 6 and parts[0] == "BB":
            x1, y1, x2, y2 = map(float, parts[2:6])
            boxes.append((parts[1], x1, y1, x2, y2))
    return labels, boxes


def split_sources(source_ids: list[str]) -> dict[str, str]:
    """Assign complete formula images to deterministic 80/10/10 splits."""
    shuffled = sorted(source_ids)
    random.Random(SEED).shuffle(shuffled)
    n = len(shuffled)
    n_train = int(n * 0.8)
    n_val = int(n * 0.1)
    return {
        **{source_id: "train" for source_id in shuffled[:n_train]},
        **{source_id: "val" for source_id in shuffled[n_train : n_train + n_val]},
        **{source_id: "test" for source_id in shuffled[n_train + n_val :]},
    }


def normalized_crop(image: Image.Image, box: tuple[float, float, float, float]) -> Image.Image:
    """Crop a symbol, add white margin, preserve aspect ratio, and invert ink."""
    x1, y1, x2, y2 = box
    left, right = sorted((x1, x2))
    top, bottom = sorted((y1, y2))
    # Floor the upper edge and ceil the lower edge; PIL's right/bottom are exclusive.
    left_i, top_i = max(0, int(left)), max(0, int(top))
    right_i, bottom_i = min(image.width, int(right + 0.999999)), min(image.height, int(bottom + 0.999999))
    if right_i <= left_i or bottom_i <= top_i:
        raise ValueError(f"Empty bounding box: {box}")

    crop = image.crop((left_i, top_i, right_i, bottom_i))
    width, height = crop.size
    margin = max(1, round(max(width, height) * PADDING_FRACTION))
    side = max(width, height) + 2 * margin
    canvas = Image.new("L", (side, side), color=255)
    canvas.paste(crop, ((side - width) // 2, (side - height) // 2))
    canvas.thumbnail((CONTENT_SIZE, CONTENT_SIZE), Image.Resampling.LANCZOS)
    centered = Image.new("L", (INPUT_SIZE, INPUT_SIZE), color=255)
    centered.paste(canvas, ((INPUT_SIZE - canvas.width) // 2, (INPUT_SIZE - canvas.height) // 2))
    return ImageOps.invert(centered)


def main() -> None:
    image_paths = sorted(IMAGE_DIR.glob("*.png"))
    if not image_paths:
        raise FileNotFoundError(f"No OffHME images found under {IMAGE_DIR}")

    source_ids = [path.stem for path in image_paths]
    splits = split_sources(source_ids)
    CROP_DIR.mkdir(parents=True, exist_ok=True)
    metadata_path = OUTPUT_DIR / "metadata.csv"
    label_counts: Counter[str] = Counter()
    split_counts: Counter[str] = Counter()
    missing_annotations: list[str] = []
    missing_labels: list[str] = []
    clipped_boxes: list[str] = []

    with metadata_path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(
            output_file,
            fieldnames=("crop", "label", "source_id", "split", "x1", "y1", "x2", "y2"),
        )
        writer.writeheader()
        crop_index = 0
        for image_path in image_paths:
            annotation_path = ANNOTATION_DIR / f"{image_path.stem}.lg"
            if not annotation_path.exists():
                missing_annotations.append(image_path.stem)
                continue
            labels, boxes = parse_annotation(annotation_path)
            with Image.open(image_path) as source:
                image = source.convert("L")
                for object_id, x1, y1, x2, y2 in boxes:
                    label = labels.get(object_id)
                    if label is None:
                        missing_labels.append(f"{image_path.stem}:{object_id}")
                        continue
                    left, right = sorted((x1, x2))
                    top, bottom = sorted((y1, y2))
                    # CROHME boxes sometimes exceed an edge by a fractional pixel
                    # because coordinates and raster dimensions are rounded separately.
                    # Clip to the visible image area instead of dropping these symbols.
                    if left < 0 or top < 0 or right > image.width or bottom > image.height:
                        clipped_boxes.append(f"{image_path.stem}:{object_id}")
                        x1 = min(max(x1, 0.0), float(image.width))
                        x2 = min(max(x2, 0.0), float(image.width))
                        y1 = min(max(y1, 0.0), float(image.height))
                        y2 = min(max(y2, 0.0), float(image.height))
                    crop_name = f"{crop_index:06d}.png"
                    normalized_crop(image, (x1, y1, x2, y2)).save(CROP_DIR / crop_name)
                    writer.writerow(
                        {
                            "crop": f"images/{crop_name}",
                            "label": label,
                            "source_id": image_path.stem,
                            "split": splits[image_path.stem],
                            "x1": x1,
                            "y1": y1,
                            "x2": x2,
                            "y2": y2,
                        }
                    )
                    crop_index += 1
                    label_counts[label] += 1
                    split_counts[splits[image_path.stem]] += 1

    print(f"Source formula images: {len(image_paths)}")
    print(f"Extracted symbol crops: {sum(label_counts.values())}")
    print(f"Unique labels: {len(label_counts)}")
    print("Crop counts by split:", dict(split_counts))
    print("Formula counts by split:", dict(Counter(splits.values())))
    print(f"Metadata: {metadata_path}")
    print("Missing annotations:", len(missing_annotations))
    print("Boxes with missing object labels:", len(missing_labels))
    print("Slightly out-of-image boxes clipped to image edge:", len(clipped_boxes))
    print("Class counts:")
    for label, count in label_counts.most_common():
        print(f"{label!r:12} {count}")


if __name__ == "__main__":
    main()
