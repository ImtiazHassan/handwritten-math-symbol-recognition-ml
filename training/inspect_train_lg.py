from pathlib import Path

ROOT = Path("data/raw/TC11_CROHME23/SymLG/train")

files = sorted(ROOT.rglob("*.lg"))

print("Training LG files:", len(files))

if not files:
    print("No training LG files found!")
    raise SystemExit(1)

sample_file = files[0]

print("\nSelected training annotation:")
print(sample_file)

print("\nContents:")
print("=" * 60)

with sample_file.open("r", encoding="utf-8", errors="replace") as f:
    for number, line in enumerate(f, start=1):
        if number > 60:
            break
        print(f"{number}: {line.rstrip()}")