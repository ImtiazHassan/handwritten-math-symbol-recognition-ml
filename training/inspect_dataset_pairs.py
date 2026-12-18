from pathlib import Path

ROOT = Path("data/raw/TC11_CROHME23/SymLG/train")

folders = [
    ROOT / "CROHME2019_train",
    ROOT / "OffHME",
]

for folder in folders:
    print("\n" + "=" * 65)
    print("FOLDER:", folder)

    files = sorted(folder.rglob("*.lg"))

    print("LG files:", len(files))

    if not files:
        continue

    sample = files[0]
    print("Sample:", sample.name)

    with sample.open("r", encoding="utf-8", errors="replace") as f:
        for number, line in enumerate(f, start=1):
            if number > 20:
                break
            print(f"{number}: {line.rstrip()}")