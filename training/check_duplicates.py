from pathlib import Path
from collections import defaultdict

ROOT = Path("data/raw/TC11_CROHME23")

for folder in ["IMG/train", "SymLG/train"]:
    stem_map = defaultdict(list)

    for path in (ROOT / folder).rglob("*"):
        if path.is_file() and path.suffix.lower() in [".png", ".lg"]:
            stem_map[path.stem].append(path)

    duplicates = {
        stem: paths
        for stem, paths in stem_map.items()
        if len(paths) > 1
    }

    print(f"\n{folder}")
    print("Unique filename stems:", len(stem_map))
    print("Duplicate stems:", len(duplicates))

    for stem, paths in list(duplicates.items())[:5]:
        print(f"\n{stem}")
        for path in paths:
            print(" ", path)