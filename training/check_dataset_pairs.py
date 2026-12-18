from pathlib import Path
from collections import defaultdict

ROOT = Path("data/raw/TC11_CROHME23")

img_root = ROOT / "IMG" / "train"
lg_root = ROOT / "SymLG" / "train"

# Collect PNG files by their containing folder
img_groups = defaultdict(dict)

for path in img_root.rglob("*.png"):
    img_groups[path.parent][path.stem] = path

# Collect LG files by their containing folder
lg_groups = defaultdict(lambda: defaultdict(list))

for path in lg_root.rglob("*.lg"):
    lg_groups[path.parent][path.stem].append(path)

print("PNG folders:", len(img_groups))
print("LG folders:", len(lg_groups))

print("\nMATCHING REPORT")
print("=" * 75)

for img_folder, img_files in sorted(img_groups.items()):
    print(f"\nIMAGE FOLDER: {img_folder.relative_to(ROOT)}")
    print("PNG count:", len(img_files))

    for lg_folder, lg_files in sorted(lg_groups.items()):
        matches = set(img_files) & set(lg_files)

        if matches:
            duplicate_matches = sum(
                len(lg_files[name]) > 1 for name in matches
            )

            print(
                f"  LG folder: {lg_folder.relative_to(ROOT)}"
                f"\n  Matching stems: {len(matches)}"
                f"\n  Ambiguous matches: {duplicate_matches}"
            )

            for name in sorted(matches)[:3]:
                print("    Example:", name)