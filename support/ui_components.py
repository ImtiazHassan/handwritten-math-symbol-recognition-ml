"""HTML building blocks for the Streamlit app's notebook-and-chalkboard look.

Owner: Muntaha. Every function returns an HTML string that ``main.py`` passes
to ``st.markdown(..., unsafe_allow_html=True)``. All user or model text is
escaped first. Styles live in ``styles/notebook.css``.
"""

from __future__ import annotations

import base64
import html
from io import BytesIO
from pathlib import Path

from PIL import Image

CSS_PATH = Path(__file__).resolve().parent.parent / "styles" / "notebook.css"


def load_css(path: Path = CSS_PATH) -> str:
    """Return the app stylesheet wrapped in a ``<style>`` tag (empty if missing)."""
    if not path.is_file():
        return ""
    return f"<style>{path.read_text(encoding='utf-8')}</style>"


def image_data_uri(image: Image.Image, max_side: int = 96) -> str:
    """Encode a small PNG thumbnail of ``image`` as a data URI."""
    thumb = image.copy()
    thumb.thumbnail((max_side, max_side))
    buffer = BytesIO()
    thumb.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def hero() -> str:
    return """
<div class="board hero">
  <div class="chalk-tray"></div>
  <p class="hero-kicker">CSE445 · handwritten text &amp; math recognition</p>
  <h1 class="chalk-title">Chalk&nbsp;&amp;&nbsp;Ink</h1>
  <p class="chalk-sub">Can’t read the board? Snap it, drop in the notes PDF,
  and let the model read it to you, one symbol at a time.</p>
</div>
"""


def scenario_cards() -> str:
    return """
<div class="scenarios">
  <div class="index-card">
    <span class="pin"></span>
    <h3>“What did sir write?”</h3>
    <p>Upload the photo of the whiteboard or the PDF your teacher shared.
    Crop the line you can’t read and decode it.</p>
    <span class="card-tag">Decode notes</span>
  </div>
  <div class="index-card tilt-right">
    <span class="pin"></span>
    <h3>“Can anyone read <em>my</em> writing?”</h3>
    <p>Write one letter, digit or symbol, take a photo and see if a model
    trained on thousands of writers reads it the way you meant.</p>
    <span class="card-tag">Check my handwriting</span>
  </div>
</div>
"""


def section_title(text: str, note: str = "") -> str:
    note_html = f'<span class="margin-note">{html.escape(note)}</span>' if note else ""
    return f'<h2 class="pen-title">{html.escape(text)}{note_html}</h2>'


def ink_meter(confidence: float) -> str:
    """A horizontal 'ink level' bar for a confidence between 0 and 1."""
    value = max(0.0, min(1.0, float(confidence)))
    level = "high" if value >= 0.8 else "mid" if value >= 0.6 else "low"
    return (
        f'<div class="ink-meter {level}" title="confidence {value:.1%}">'
        f'<div class="ink-fill" style="width:{value * 100:.1f}%"></div>'
        f'<span>{value:.0%}</span></div>'
    )


def symbol_cards(items: list[dict]) -> str:
    """Sticky-note cards: thumbnail, prediction and confidence for each symbol.

    Each item needs ``thumb`` (data URI), ``prediction``, ``confidence``,
    ``model`` and ``low`` (bool). Items with ``space_before`` get a gap.
    """
    cards = []
    for index, item in enumerate(items, start=1):
        classes = "sym-card low" if item.get("low") else "sym-card"
        if item.get("space_before"):
            cards.append('<div class="word-gap"></div>')
        cards.append(
            f'<div class="{classes}">'
            f'<span class="sym-index">#{index}</span>'
            f'<img src="{html.escape(item["thumb"], quote=True)}" alt="symbol {index}"/>'
            f'<div class="sym-pred">{html.escape(str(item["prediction"]))}</div>'
            f'{ink_meter(item["confidence"])}'
            f'<div class="sym-model">{html.escape(str(item["model"]))} model</div>'
            "</div>"
        )
    return f'<div class="sym-strip">{"".join(cards)}</div>'


def board_line(line: str, caption: str) -> str:
    """Show a decoded line written in chalk on a small board."""
    shown = html.escape(line) if line.strip() else "&nbsp;"
    return (
        '<div class="board result-board">'
        f'<div class="chalk-line">{shown}</div>'
        f'<div class="chalk-caption">{html.escape(caption)}</div>'
        "</div>"
    )


def verdict_stamp(level: str, headline: str, tip: str, prediction: str, confidence: float) -> str:
    """A teacher's rubber stamp for the handwriting check."""
    labels = {"clear": "CLEAR", "readable": "READABLE", "confused": "TRY AGAIN"}
    stamp = labels.get(level, level.upper())
    return (
        f'<div class="verdict {html.escape(level)}">'
        f'<div class="stamp">{html.escape(stamp)}</div>'
        '<div class="verdict-body">'
        f'<div class="verdict-read">model read: <b>{html.escape(prediction)}</b></div>'
        f'{ink_meter(confidence)}'
        f'<p class="verdict-head">{html.escape(headline)}</p>'
        f'<p class="verdict-tip">✎ {html.escape(tip)}</p>'
        "</div></div>"
    )


def score_badge(attempts: int, readable: int) -> str:
    rate = f"{readable / attempts:.0%}" if attempts else "–"
    return (
        '<div class="score-badge">'
        f'<div><b>{attempts}</b><span>tries</span></div>'
        f'<div><b>{readable}</b><span>readable</span></div>'
        f'<div><b>{rate}</b><span>legibility</span></div>'
        "</div>"
    )


def pipeline_steps() -> str:
    steps = [
        ("1", "Upload", "photo, scan or PDF page"),
        ("2", "Crop & split", "one line → single symbols"),
        ("3", "Preprocess", "grayscale · threshold · centre · 28×28"),
        ("4", "Recognize", "EMNIST text model / math symbol model"),
        ("5", "You correct", "fixes go to the correction log"),
    ]
    items = "".join(
        f'<div class="step"><span class="step-num">{n}</span><b>{t}</b><small>{d}</small></div>'
        for n, t, d in steps
    )
    return f'<div class="steps">{items}</div>'


__all__ = [
    "board_line",
    "hero",
    "image_data_uri",
    "ink_meter",
    "load_css",
    "pipeline_steps",
    "scenario_cards",
    "score_badge",
    "section_title",
    "symbol_cards",
    "verdict_stamp",
]
