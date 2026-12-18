"""Create report-ready SVG plots from saved math-symbol evaluation outputs."""

from __future__ import annotations

import csv
import html
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "data/processed/offhme_symbols"
EVALUATION = RESULTS / "evaluation.json"
CONFUSION = RESULTS / "confusion_matrix.csv"
OUTPUT_DIR = ROOT / "docs"


def load_confusion() -> tuple[list[str], list[list[int]]]:
    with CONFUSION.open(newline="", encoding="utf-8") as file:
        rows = list(csv.reader(file))
    return rows[0][1:], [[int(value) for value in row[1:]] for row in rows[1:]]


def svg_header(width: int, height: int, title: str, description: str) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-labelledby="title desc">'
        f'<title id="title">{html.escape(title)}</title>'
        f'<desc id="desc">{html.escape(description)}</desc>'
        '<style>text{font-family:Arial,Helvetica,sans-serif;fill:#17212b}'
        '.small{font-size:12px}.label{font-size:13px}.title{font-size:21px;font-weight:700}'
        '.subtitle{font-size:14px;fill:#536273}</style>'
    )


def confusion_svg(labels: list[str], matrix: list[list[int]], accuracy: float) -> str:
    cell = 19
    left, top, right, bottom = 130, 100, 95, 185
    size = len(labels)
    grid = size * cell
    width, height = left + grid + right, top + grid + bottom
    parts = [svg_header(width, height, f"{size}-class math symbol CNN confusion matrix",
                        "Row-normalized held-out confusion matrix. Hover over a cell for its count and percentage.")]
    parts.append(f'<text x="{left}" y="35" class="title">Math symbol CNN — held-out confusion matrix</text>')
    parts.append(f'<text x="{left}" y="60" class="subtitle">Row-normalized by true class · test accuracy {accuracy:.2f}%</text>')
    parts.append(f'<text x="{left + grid/2}" y="{height-18}" text-anchor="middle" class="label">Predicted label</text>')
    parts.append(f'<text x="24" y="{top + grid/2}" text-anchor="middle" class="label" transform="rotate(-90 24 {top + grid/2})">True label</text>')
    for i, label in enumerate(labels):
        y = top + i * cell + cell * 0.7
        parts.append(f'<text x="{left-10}" y="{y:.1f}" text-anchor="end" class="small">{html.escape(label)}</text>')
        x = left + i * cell + cell / 2
        parts.append(f'<text x="{x:.1f}" y="{top+grid+12}" text-anchor="start" class="small" transform="rotate(90 {x:.1f} {top+grid+12})">{html.escape(label)}</text>')
        total = sum(matrix[i])
        for j, count in enumerate(matrix[i]):
            pct = count / total * 100 if total else 0.0
            intensity = min(1.0, pct / 100)
            red, green, blue = (round(247 - 210 * intensity), round(250 - 165 * intensity), round(252 - 105 * intensity))
            color = f'#{red:02x}{green:02x}{blue:02x}'
            x0, y0 = left + j * cell, top + i * cell
            parts.append(f'<rect x="{x0}" y="{y0}" width="{cell}" height="{cell}" fill="{color}" stroke="#fff" stroke-width="0.45"><title>True {html.escape(label)} → predicted {html.escape(labels[j])}: {count} ({pct:.1f}%)</title></rect>')
    legend_x, legend_y = left + grid + 25, top + 20
    parts.append(f'<text x="{legend_x}" y="{legend_y}" class="small">Correct</text>')
    parts.append(f'<rect x="{legend_x}" y="{legend_y+10}" width="18" height="18" fill="#2563a6"/>')
    parts.append(f'<text x="{legend_x+24}" y="{legend_y+24}" class="small">higher %</text>')
    parts.append('</svg>')
    return ''.join(parts)


def f1_svg(labels: list[str], report: dict) -> str:
    metrics = [(label, report["test"][label]["f1-score"] * 100,
                int(report["test"][label]["support"])) for label in labels]
    metrics.sort(key=lambda item: item[1])
    width, top, row_height, bottom = 960, 95, 23, 55
    height = top + len(metrics) * row_height + bottom
    x0, scale = 105, 6.5
    class_count = len(labels)
    parts = [svg_header(width, height, "Per-class test F1", f"Held-out F1 score and sample count for all {class_count} labels.")]
    parts.append(f'<text x="105" y="35" class="title">Per-class test F1 — {class_count} math symbol labels</text>')
    parts.append('<text x="105" y="59" class="subtitle">Held-out test split · bar labels show F1 and support</text>')
    for tick in range(0, 101, 20):
        x = x0 + tick * scale
        parts.append(f'<line x1="{x}" y1="{top-8}" x2="{x}" y2="{height-bottom}" stroke="#d9e0e7"/>')
        parts.append(f'<text x="{x}" y="{height-25}" text-anchor="middle" class="small">{tick}%</text>')
    for index, (label, score, support) in enumerate(metrics):
        y = top + index * row_height
        parts.append(f'<text x="{x0-12}" y="{y+13}" text-anchor="end" class="small">{html.escape(label)}</text>')
        color = '#b45309' if score < 90 else '#3572a5'
        parts.append(f'<rect x="{x0}" y="{y}" width="{score*scale:.1f}" height="15" rx="2" fill="{color}"/>')
        parts.append(f'<text x="{x0 + score*scale + 7:.1f}" y="{y+12}" class="small">{score:.1f}% · n={support}</text>')
    parts.append('</svg>')
    return ''.join(parts)


def main() -> None:
    if not EVALUATION.is_file() or not CONFUSION.is_file():
        raise FileNotFoundError(
            "Evaluation outputs not found. Train the model first with "
            "`python training/train_math_cnn.py --augment`."
        )
    report = json.loads(EVALUATION.read_text(encoding="utf-8"))
    labels, matrix = load_confusion()
    if labels != report["classes"]:
        raise ValueError("Confusion matrix labels do not match evaluation class order")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "math_confusion_matrix.svg").write_text(
        confusion_svg(labels, matrix, report["test"]["accuracy"] * 100), encoding="utf-8"
    )
    (OUTPUT_DIR / "math_per_class_f1.svg").write_text(
        f1_svg(labels, report), encoding="utf-8"
    )
    print(f"Saved figures under {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
