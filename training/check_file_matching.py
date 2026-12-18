
from pathlib import Path

ROOT = Path("data/raw/TC11_CROHME23")

img_root = ROOT / "IMG" / "train"
lg_root = ROOT / "SymLG" / "train"

images = {
    p.stem for p in img_root.rglob("*.png")
}

annotations = {
    p.stem for p in lg_root.rglob("*.lg")
}

print("Training PNG files:", len(images))
print("Training LG files:", len(annotations))

print("\nMatching filenames:", len(images & annotations))
print("PNG without matching LG:", len(images - annotations))
print("LG without matching PNG:", len(annotations - images))

print("\nSample PNG filenames:")
for name in sorted(images)[:10]:
    print(name)

print("\nSample LG filenames:")
for name in sorted(annotations)[:10]:
    print(name)
