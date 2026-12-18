from pathlib import Path
from PIL import Image

ROOT = Path("data/raw/TC11_CROHME23")

image_path = ROOT / "IMG/train/OffHME/00001.png"
annotation_path = ROOT / "SymLG/train/OffHME/00001.lg"

# Inspect image dimensions
with Image.open(image_path) as image:
    print("IMAGE:", image_path)
    print("Image dimensions:", image.size)
    print("Image mode:", image.mode)

# Inspect symbol labels and bounding boxes
print("\nANNOTATION:", annotation_path)
print("=" * 65)

with annotation_path.open(
    "r", encoding="utf-8", errors="replace"
) as file:

    for line in file:
        if line.startswith("O,") or line.startswith("BB,"):
            print(line.rstrip())