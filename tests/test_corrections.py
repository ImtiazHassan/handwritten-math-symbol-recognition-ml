"""Tests for the correction log."""

import csv
from io import StringIO

from support.corrections import Correction, make_correction, summarize, to_csv, upsert


def entry(predicted: str, corrected: str, confidence: float = 0.5) -> Correction:
    return make_correction("decode", "text", predicted, corrected, confidence)


def test_make_correction_cleans_values():
    item = make_correction("check", "math", "×", "  x ", 0.876543)
    assert item.corrected == "x"
    assert item.confidence == 0.8765
    assert item.was_wrong
    assert len(item.time) == 19


def test_csv_has_header_and_one_row_per_entry():
    text = to_csv([entry("1", "7"), entry("A", "A")])
    rows = list(csv.DictReader(StringIO(text)))
    assert len(rows) == 2
    assert rows[0]["predicted"] == "1" and rows[0]["corrected"] == "7"
    assert set(rows[0]) == {"time", "source", "mode", "predicted", "corrected", "confidence"}


def test_csv_of_empty_log_is_only_header():
    assert to_csv([]).strip().split(",")[0] == "time"


def test_summary_counts_and_confusions():
    log = [entry("1", "7"), entry("1", "7"), entry("O", "0"), entry("A", "A")]
    stats = summarize(log)
    assert stats["total"] == 4
    assert stats["corrected"] == 3
    assert stats["agreement"] == 0.25
    assert stats["top_confusions"][0] == ("1", "7", 2)


def test_summary_of_empty_log():
    assert summarize([])["agreement"] is None


def test_upsert_replaces_same_symbol():
    log, index = [], {}
    upsert(log, index, "run-1:0", entry("1", "1"))
    upsert(log, index, "run-1:0", entry("1", "7"))
    upsert(log, index, "run-1:1", entry("+", "+"))
    assert [e.corrected for e in log] == ["7", "+"]
