"""Correction log: what the model read and what the user says it should be.

Owner: Muntaha. Every time a user fixes a prediction in the app, one entry is
recorded. The log can be downloaded as CSV for error analysis (which symbols
the models confuse on real handwriting). Nothing is sent anywhere; the log
lives only in the browser session.
"""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass, fields
from datetime import datetime
from io import StringIO


@dataclass(frozen=True)
class Correction:
    time: str
    source: str  # which part of the app: "decode" or "check"
    mode: str  # "text", "math" or "mixed"
    predicted: str
    corrected: str
    confidence: float

    @property
    def was_wrong(self) -> bool:
        return self.predicted != self.corrected


def make_correction(source: str, mode: str, predicted: str, corrected: str, confidence: float) -> Correction:
    """Create a log entry stamped with the current time."""
    return Correction(
        time=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        source=source,
        mode=mode,
        predicted=str(predicted),
        corrected=str(corrected).strip(),
        confidence=round(float(confidence), 4),
    )


def to_csv(entries: list[Correction]) -> str:
    """Serialize the log as CSV text with a header row."""
    buffer = StringIO()
    writer = csv.DictWriter(buffer, fieldnames=[f.name for f in fields(Correction)], lineterminator="\n")
    writer.writeheader()
    for entry in entries:
        writer.writerow(asdict(entry))
    return buffer.getvalue()


def summarize(entries: list[Correction]) -> dict:
    """Count entries, corrections and the most frequent confusions."""
    wrong = [entry for entry in entries if entry.was_wrong]
    confusions: dict[tuple[str, str], int] = {}
    for entry in wrong:
        key = (entry.predicted, entry.corrected)
        confusions[key] = confusions.get(key, 0) + 1
    top = sorted(confusions.items(), key=lambda item: (-item[1], item[0]))[:5]
    return {
        "total": len(entries),
        "corrected": len(wrong),
        "agreement": (len(entries) - len(wrong)) / len(entries) if entries else None,
        "top_confusions": [(predicted, corrected, count) for (predicted, corrected), count in top],
    }


def upsert(entries: list[Correction], key_index: dict, key: str, entry: Correction) -> None:
    """Add ``entry`` or replace the earlier entry recorded under ``key``.

    Editing the same symbol twice must not count as two corrections.
    """
    if key in key_index:
        entries[key_index[key]] = entry
    else:
        key_index[key] = len(entries)
        entries.append(entry)


__all__ = ["Correction", "make_correction", "summarize", "to_csv", "upsert"]
