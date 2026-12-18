from pathlib import Path
from collections import Counter

ROOT = Path("data/raw/TC11_CROHME23/SymLG/train/OffHME")

label_counts = Counter()
total_objects = 0
files_with_objects = 0
total_files = 0

for file_path in ROOT.glob("*.lg"):
    total_files += 1
    file_objects = 0

    with file_path.open(
        "r", encoding="utf-8", errors="replace"
    ) as f:

        for line in f:
            parts = [part.strip() for part in line.split(",")]

            if len(parts) >= 4 and parts[0] == "O":
                label = parts[2]

                label_counts[label] += 1
                total_objects += 1
                file_objects += 1

    if file_objects > 0:
        files_with_objects += 1

print("=" * 55)
print("OFFHME SYMBOL LABEL INVENTORY")
print("=" * 55)

print("Annotation files:", total_files)
print("Files containing symbols:", files_with_objects)
print("Total symbol objects:", total_objects)
print("Unique symbol labels:", len(label_counts))

print("\nSYMBOL COUNTS")
print("-" * 35)

for label, count in label_counts.most_common():
    print(f"{label!r:15} : {count:6}")
    