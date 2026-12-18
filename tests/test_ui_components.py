"""Tests for the HTML building blocks of the app."""

from PIL import Image

from support import ui_components as ui


def test_css_is_loaded():
    css = ui.load_css()
    assert css.startswith("<style>") and ".sym-card" in css


def test_missing_css_gives_empty_string(tmp_path):
    assert ui.load_css(tmp_path / "missing.css") == ""


def test_thumbnail_is_png_data_uri():
    uri = ui.image_data_uri(Image.new("L", (300, 120), 255), max_side=60)
    assert uri.startswith("data:image/png;base64,")


def test_ink_meter_levels_and_clamping():
    assert "high" in ui.ink_meter(0.95)
    assert "mid" in ui.ink_meter(0.7)
    assert "low" in ui.ink_meter(0.2)
    assert "width:100.0%" in ui.ink_meter(1.7)


def test_symbol_cards_escape_model_output():
    item = {"thumb": "data:image/png;base64,AAAA", "prediction": "<b>", "confidence": 0.4, "model": "text", "low": True}
    html = ui.symbol_cards([item, dict(item, space_before=True, low=False)])
    assert "&lt;b&gt;" in html and "<b>" not in html
    assert html.count("sym-card low") == 1
    assert "word-gap" in html


def test_board_line_and_verdict_escape_text():
    assert "&lt;script&gt;" in ui.board_line("<script>", "caption")
    stamp = ui.verdict_stamp("confused", "You meant “1”", "tip & trick", "I", 0.5)
    assert "TRY AGAIN" in stamp and "tip &amp; trick" in stamp


def test_score_badge():
    assert "50%" in ui.score_badge(4, 2)
    assert "–" in ui.score_badge(0, 0)
