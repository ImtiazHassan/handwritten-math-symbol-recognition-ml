from pathlib import Path
from PIL import Image, ImageDraw

ROOT = Path("data/raw/TC11_CROHME23")

image_path = ROOT / "IMG/train/OffHME/00001.png"
annotation_path = ROOT / "SymLG/train/OffHME/00001.lg"

image = Image.open(image_path).convert("RGB")
draw = ImageDraw.Draw(image)

with annotation_path.open(
    "r", encoding="utf-8", errors="replace"
) as file:

    for line in file:
        if not line.startswith("BB,"):
            continue

        parts = [p.strip() for p in line.split(",")]

        symbol_id = parts[1]

        x1 = float(parts[2])
        y1 = float(parts[3])
        x2 = float(parts[4])
        y2 = float(parts[5])

        # Normalize coordinate order
        left = round(min(x1, x2))
        right = round(max(x1, x2))
        top = round(min(y1, y2))
        bottom = round(max(y1, y2))

        draw.rectangle(
            (left, top, right, bottom),
            outline="red",
            width=2
        )

        draw.text(
            (left, max(0, top - 12)),
            symbol_id,
            fill="blue"
        )

output_path = Path("training/offhme_bbox_preview.png")
image.save(output_path)

print("Preview saved:", output_path)
print("Image dimensions:", image.size)