"""Chalk & Ink — Streamlit app for handwritten text and math symbol recognition.

Owner: Muntaha.  Run with:  python chalk_ink.py

(The team's main app, InkMind, is ``main.py``. This is the second app, built
for students reading teachers' notes. ``python chalk_ink.py`` starts it with
its own light theme; ``.streamlit/config.toml`` holds InkMind's dark theme.)

Two ways to use it:
  * Decode notes — upload a photo of the board, a scan, or the PDF of class
    notes, crop the line you cannot read, and the models read it symbol by
    symbol. Fix any mistake; fixes go to the correction log.
  * Check my handwriting — write one letter, digit or symbol and see whether
    the model reads it the way you meant.

The app reaches the models only through ``support.pipeline.run_pipeline``
(wrapped by ``support.note_decoder``). It never loads a model itself.
"""

from __future__ import annotations

import hashlib
import subprocess
import sys
import time
from pathlib import Path

import streamlit as st
from streamlit.runtime.scriptrunner import get_script_run_ctx

# Chalk & Ink's own theme. It is passed on the command line so it overrides the
# shared .streamlit/config.toml (InkMind's dark theme) for this app only.
THEME_FLAGS = [
    "--theme.base=light",
    "--theme.primaryColor=#2b59c3",
    "--theme.backgroundColor=#fbf8ef",
    "--theme.secondaryBackgroundColor=#f1ead3",
    "--theme.textColor=#1f2a44",
    "--server.maxUploadSize=15",
]

if __name__ == "__main__" and get_script_run_ctx(suppress_warning=True) is None:
    # Started with "python chalk_ink.py": relaunch through Streamlit with the theme,
    # before the heavier imports below.
    sys.exit(subprocess.call([sys.executable, "-m", "streamlit", "run", __file__, *THEME_FLAGS, *sys.argv[1:]]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

from support import ui_components as ui  # noqa: E402
from support.corrections import make_correction, summarize, to_csv, upsert  # noqa: E402
from support.document_input import (
    IMAGE_TYPES,
    MAX_UPLOAD_MB,
    SUPPORTED_TYPES,
    DocumentError,
    crop_fraction,
    draw_crop_box,
    load_document,
)  # noqa: E402
from support.note_decoder import (
    LOW_CONFIDENCE,
    join_symbols,
    legibility_verdict,
    normalize_symbol,
    read_symbol,
    same_symbol,
    to_latex,
)  # noqa: E402
from support.segmentation import Symbol, as_paper_image, segment_line, to_dark_on_light  # noqa: E402

ROOT = Path(__file__).resolve().parent
SAMPLES_DIR = ROOT / "examples" / "samples"
MODELS_DIR = ROOT / "models"

# Ready-made inputs so the app can be tried without a file. ``crop`` is
# (left, right, top, bottom) as fractions of the page.
SAMPLES = {
    "Teacher's notes — PDF, 2 pages": {"file": "teacher_notes.pdf", "crop": (0.11, 0.94, 0.33, 0.47), "mode": "math"},
    "Chalkboard photo — 7 × 8 = 56": {"file": "board_photo.jpg", "crop": (0.04, 0.96, 0.18, 0.82), "mode": "math"},
    "A student's word — HELLO": {"file": "student_word.png", "crop": (0.0, 1.0, 0.0, 1.0), "mode": "text"},
}
CHECK_SAMPLE = "check_letter_A.png"
MODE_LABELS = {
    "text": "Text — letters & digits",
    "math": "Math — equations: digits, + − = x, ( ), √ …",
    "mixed": "Mixed — text first, math when unsure",
}
MATH_SYMBOLS = {"+", "-", "×", "÷", "=", "(", ")", "[", "]", "√", "α", "θ", "π"}


# --------------------------------------------------------------------- state
def init_state() -> None:
    st.session_state.setdefault("corrections", [])
    st.session_state.setdefault("correction_keys", {})
    st.session_state.setdefault("decode", None)
    st.session_state.setdefault("checks", [])
    st.session_state.setdefault("run_counter", 0)


def show_image(image, caption: str | None = None) -> None:
    st.image(image, caption=caption, width="stretch")


@st.cache_data(show_spinner=False, max_entries=8)
def cached_pages(data: bytes, filename: str) -> list[Image.Image]:
    return load_document(data, filename)


def file_key(data: bytes) -> str:
    return hashlib.sha1(data).hexdigest()[:12]


MATH_CHECKPOINT = MODELS_DIR / "math_symbol_cnn.pt"


def model_status() -> dict[str, bool]:
    """Which of the two models the pipeline uses are installed on this machine."""
    from support.recognizer import character_model_available

    return {"text": character_model_available(), "math": MATH_CHECKPOINT.is_file()}


def short_paths(message: str) -> str:
    """Show repository paths as models/..., not the full path on this laptop."""
    for root in {str(ROOT), ROOT.as_posix()}:
        message = message.replace(root + "\\", "").replace(root + "/", "")
    return message


def explain_error(error: Exception) -> None:
    """Show a pipeline error in words a classmate understands."""
    if isinstance(error, FileNotFoundError):
        st.error(f"A trained model is missing. {short_paths(str(error))}")
        st.info(
            "Model files are not committed to Git. See `models/README.md` and `data/README.md`: "
            "math mode needs Sonali's checkpoint `models/math_symbol_cnn.pt`."
        )
    else:
        st.error(f"Could not read this image: {short_paths(str(error))}")


# ---------------------------------------------------------------- choose file
def pick_source(prefix: str, allow_pdf: bool, samples: dict) -> tuple[bytes, str, dict] | None:
    """Let the user upload, photograph or pick a sample. Returns (bytes, name, preset)."""
    choice = st.radio(
        "Where is the handwriting?",
        ["Upload a file", "Take a photo", "Try a sample"],
        horizontal=True,
        key=f"{prefix}-source",
    )
    if choice == "Upload a file":
        types = list(SUPPORTED_TYPES if allow_pdf else IMAGE_TYPES)
        label = "Photo, scan or PDF of the notes" if allow_pdf else "Photo of your handwriting"
        uploaded = st.file_uploader(
            label, type=types, key=f"{prefix}-upload",
            help=f"{', '.join(t.upper() for t in types)} · up to {MAX_UPLOAD_MB} MB",
        )
        return (uploaded.getvalue(), uploaded.name, {}) if uploaded else None
    if choice == "Take a photo":
        shot = st.camera_input("Hold the page flat and fill the frame", key=f"{prefix}-camera")
        return (shot.getvalue(), "camera.jpg", {}) if shot else None

    name = st.selectbox("Sample", list(samples), key=f"{prefix}-sample")
    preset = samples[name]
    path = SAMPLES_DIR / preset["file"]
    if not path.is_file():
        st.warning(f"Sample file {path.name} is missing. Run: python examples/make_samples.py")
        return None
    return path.read_bytes(), path.name, preset


# ------------------------------------------------------------------- decoding
def decode_symbols(symbols: list[Symbol], mode: str) -> list:
    readings = []
    progress = st.progress(0.0, text="Reading symbols…")
    try:
        for index, symbol in enumerate(symbols, start=1):
            readings.append(read_symbol(symbol.image, mode))
            progress.progress(index / len(symbols), text=f"Reading symbol {index} of {len(symbols)}…")
    finally:
        progress.empty()  # also when a model is missing
    return readings


def run_decode(region: Image.Image, mode: str, single: bool, doc: str) -> None:
    if single:
        gray, chalk = to_dark_on_light(region)
        paper = Image.fromarray(gray, mode="L")
        symbols = [Symbol(paper, (0, 0, paper.width, paper.height))]
        warnings = []
    else:
        seg = segment_line(region)
        symbols, warnings, chalk = seg.symbols, seg.warnings, seg.light_on_dark

    if not symbols:
        st.session_state.decode = {"id": None, "doc": doc, "warnings": warnings or ["No handwriting found."]}
        return

    started = time.perf_counter()
    readings = decode_symbols(symbols, mode)
    total_ms = (time.perf_counter() - started) * 1000.0

    st.session_state.run_counter += 1
    st.session_state.decode = {
        "id": f"decode-{st.session_state.run_counter}",
        "doc": doc,
        "mode": mode,
        "chalk": chalk,
        "warnings": warnings,
        "total_ms": total_ms,
        "missing": sorted({name for reading in readings for name in reading.missing}),
        "items": [
            {
                "thumb": ui.image_data_uri(symbol.image),
                "space_before": symbol.space_before,
                "prediction": reading.prediction,
                "confidence": reading.confidence,
                "model": reading.model,
                "low": reading.is_low,
            }
            for symbol, reading in zip(symbols, readings)
        ],
    }


def show_decode_result(doc: str) -> None:
    result = st.session_state.decode
    if not result or result.get("doc") != doc:
        return
    for warning in result["warnings"]:
        st.warning(warning)
    if not result.get("id"):
        return

    items = result["items"]
    for name in result.get("missing", []):
        st.warning(f"The {name} model is not trained yet, so mixed mode used only the other model.")
    if result["chalk"]:
        st.caption("🟩 Chalkboard detected (light writing on a dark board) — colours were flipped before reading.")

    st.markdown(ui.section_title("What the model read", "pink notes = not sure"), unsafe_allow_html=True)
    st.markdown(ui.symbol_cards(items), unsafe_allow_html=True)

    table = pd.DataFrame(
        {
            "symbol": [item["thumb"] for item in items],
            "read as": [item["prediction"] for item in items],
            "confidence": [item["confidence"] for item in items],
            "model": [item["model"] for item in items],
            "correct to": [item["prediction"] for item in items],
        }
    )
    st.caption("Wrong symbol? Type the right one in **correct to**.")
    edited = st.data_editor(
        table,
        key=f"editor-{result['id']}",
        hide_index=False,
        width="stretch",
        disabled=["symbol", "read as", "confidence", "model"],
        column_config={
            "symbol": st.column_config.ImageColumn("symbol", width="small"),
            "confidence": st.column_config.ProgressColumn("confidence", min_value=0.0, max_value=1.0, format="percent"),
            "correct to": st.column_config.TextColumn("correct to", max_chars=4, required=True),
        },
    )
    fixed = [str(value).strip() or item["prediction"] for value, item in zip(edited["correct to"], items)]
    spaces = [item["space_before"] for item in items]
    line = join_symbols(fixed, spaces)
    n_fixed = sum(1 for value, item in zip(fixed, items) if value != item["prediction"])
    mean_conf = float(np.mean([item["confidence"] for item in items]))
    low = sum(1 for item in items if item["confidence"] < LOW_CONFIDENCE)
    caption = (
        f"{len(items)} symbols · mean confidence {mean_conf:.0%} · {low} unsure · "
        f"{result['total_ms'] / len(items):.0f} ms per symbol"
        + (f" · includes {n_fixed} fix{'es' if n_fixed != 1 else ''} by you" if n_fixed else "")
    )
    st.markdown(ui.board_line(line, caption), unsafe_allow_html=True)

    if result["mode"] in ("math", "mixed"):
        with st.expander("LaTeX", expanded=result["mode"] == "math"):
            latex = to_latex(line)
            st.latex(latex)
            st.code(latex, language="latex")

    left, right = st.columns(2)
    if left.button("✓ Save to correction log", key=f"save-{result['id']}", width="stretch"):
        for index, (item, value) in enumerate(zip(items, fixed)):
            entry = make_correction("decode", item["model"], item["prediction"], value, item["confidence"])
            upsert(st.session_state.corrections, st.session_state.correction_keys, f"{result['id']}:{index}", entry)
        st.toast(f"Saved {len(items)} symbols ({n_fixed} fixed) to the correction log.")
    right.download_button(
        "⬇ Download decoded text", line.encode("utf-8"), file_name="decoded_line.txt",
        mime="text/plain", key=f"dl-{result['id']}", width="stretch",
    )


def decode_tab() -> None:
    st.markdown(ui.section_title("Decode notes", "board photo · scan · PDF"), unsafe_allow_html=True)
    picked = pick_source("decode", allow_pdf=True, samples=SAMPLES)
    if picked is None:
        st.info("Upload the notes you can’t read, take a photo, or try a sample.")
        return

    data, filename, preset = picked
    try:
        pages = cached_pages(data, filename)
    except DocumentError as error:
        st.error(str(error))
        return

    key = file_key(data)
    page_index = 0
    if len(pages) > 1:
        page_index = st.select_slider(
            "Page", options=list(range(len(pages))), format_func=lambda i: f"{i + 1} / {len(pages)}",
            key=f"page-{key}",
        )
    page = pages[page_index]

    default = preset.get("crop", (0.0, 1.0, 0.0, 1.0)) if page_index == 0 else (0.0, 1.0, 0.0, 1.0)
    preview_col, controls_col = st.columns([3, 2], gap="large")
    with controls_col:
        st.markdown("**1 · Select one line**")
        left, right = st.slider("Left ↔ right", 0.0, 1.0, (default[0], default[1]), 0.01, key=f"x-{key}-{page_index}")
        top, bottom = st.slider("Top ↕ bottom", 0.0, 1.0, (default[2], default[3]), 0.01, key=f"y-{key}-{page_index}")
        valid = right - left >= 0.02 and bottom - top >= 0.02
        st.markdown("**2 · What kind of writing?**")
        modes = list(MODE_LABELS)
        mode = st.radio(
            "Recognition mode", modes, index=modes.index(preset.get("mode", "text")),
            format_func=MODE_LABELS.get, key=f"mode-{key}", label_visibility="collapsed",
        )
        single = st.toggle("The selection is a single symbol", key=f"single-{key}",
                           help="Skip splitting and read the whole selection as one character.")
        go = st.button("✎ Decode", type="primary", disabled=not valid, width="stretch", key=f"go-{key}")
        if not valid:
            st.caption("The selection is too small; widen it.")
    with preview_col:
        if valid:
            show_image(draw_crop_box(page, left, top, right, bottom), f"{filename} · page {page_index + 1}")
            region = crop_fraction(page, left, top, right, bottom)
        else:
            show_image(page, filename)
            region = None

    if go and region is not None:
        try:
            run_decode(region, mode, single, key)
        except (FileNotFoundError, RuntimeError, ValueError, TypeError) as error:
            st.session_state.decode = None
            explain_error(error)
    show_decode_result(key)


# ------------------------------------------------------- handwriting check
def model_view(image: Image.Image) -> np.ndarray | None:
    """The 28×28 array the model receives, for display only."""
    try:
        from support.preprocessing import preprocess_image

        array = np.asarray(preprocess_image(image, 28), dtype=np.float32)
        return np.squeeze(array)
    except Exception:  # display only; the recognizer reports real errors
        return None


def check_tab() -> None:
    st.markdown(ui.section_title("Check my handwriting", "is it readable?"), unsafe_allow_html=True)
    st.write(
        "Write **one** letter, digit or math symbol on paper, take a photo, and tell us what you meant. "
        "A model trained on thousands of writers will say whether it reads it the same way."
    )
    input_col, result_col = st.columns([1, 1], gap="large")
    with input_col:
        intended = st.text_input("What did you write?", max_chars=1, placeholder="e.g. A, 7, ÷", key="check-intended")
        picked = pick_source("check", allow_pdf=False, samples={"Letter A on lined paper": {"file": CHECK_SAMPLE}})
        if picked and picked[1] == CHECK_SAMPLE and not intended:
            st.caption("This sample is a handwritten **A** — type A above.")
        symbol = normalize_symbol(intended) if intended else ""
        mode = "math" if symbol in MATH_SYMBOLS else "text"
        if symbol:
            st.caption(f"Using the **{mode}** model for “{symbol}”.")
        image = None
        if picked:
            try:
                image = cached_pages(picked[0], picked[1])[0]
                show_image(image, "Your writing")
            except DocumentError as error:
                st.error(str(error))
        ready = image is not None and bool(symbol)
        go = st.button("Check it ✓", type="primary", disabled=not ready, key="check-go", width="stretch")

    with result_col:
        if go and image is not None:
            try:
                reading = read_symbol(as_paper_image(image), mode)
            except (FileNotFoundError, RuntimeError, ValueError, TypeError) as error:
                explain_error(error)
            else:
                verdict = legibility_verdict(symbol, reading)
                st.session_state.checks.append(
                    {"meant": symbol, "read as": reading.prediction, "confidence": reading.confidence,
                     "verdict": verdict.level, "ms": round(reading.millis, 1)}
                )
                # "c" read as "C" counts as correct (EMNIST merges look-alike cases).
                truth = reading.prediction if same_symbol(symbol, reading.prediction) else symbol
                entry = make_correction("check", reading.model, reading.prediction, truth, reading.confidence)
                upsert(st.session_state.corrections, st.session_state.correction_keys,
                       f"check-{len(st.session_state.checks)}", entry)
                st.markdown(
                    ui.verdict_stamp(verdict.level, verdict.headline, verdict.tip, reading.prediction, reading.confidence),
                    unsafe_allow_html=True,
                )
                seen = model_view(as_paper_image(image))
                if seen is not None:
                    with st.expander("What the model sees (28×28)"):
                        st.image(np.kron(seen, np.ones((6, 6))), clamp=True, width=168)
                        st.caption("Cropped, centred and scaled — white ink on black, like the training data.")

        checks = st.session_state.checks
        if checks:
            readable = sum(1 for c in checks if c["verdict"] != "confused")
            st.markdown(ui.score_badge(len(checks), readable), unsafe_allow_html=True)
            st.dataframe(
                pd.DataFrame(checks[::-1]), hide_index=True, width="stretch",
                column_config={"confidence": st.column_config.ProgressColumn(min_value=0.0, max_value=1.0, format="percent")},
            )
        elif not go:
            st.info("Your results and legibility score will appear here.")


# ------------------------------------------------------------ correction log
def log_tab() -> None:
    st.markdown(ui.section_title("Correction log", "what the models got wrong"), unsafe_allow_html=True)
    entries = st.session_state.corrections
    if not entries:
        st.info("No entries yet. Save a decoded line or run a handwriting check — every symbol is logged here.")
        return

    stats = summarize(entries)
    a, b, c = st.columns(3)
    a.metric("Symbols logged", stats["total"])
    b.metric("Fixed by users", stats["corrected"])
    c.metric("Model agreed", f"{stats['agreement']:.0%}")
    if stats["top_confusions"]:
        st.markdown("**Most common mix-ups:** " + " · ".join(
            f"`{p}` → `{q}` ×{n}" for p, q, n in stats["top_confusions"]
        ))
    st.dataframe(
        pd.DataFrame([vars(entry) for entry in entries]), hide_index=True, width="stretch",
        column_config={"confidence": st.column_config.ProgressColumn(min_value=0.0, max_value=1.0, format="percent")},
    )
    left, right = st.columns(2)
    left.download_button("⬇ Download CSV", to_csv(entries).encode("utf-8"), file_name="corrections.csv",
                         mime="text/csv", width="stretch")
    if right.button("Clear log", width="stretch"):
        st.session_state.corrections = []
        st.session_state.correction_keys = {}
        st.rerun()


# -------------------------------------------------------------- how it works
def about_tab() -> None:
    st.markdown(ui.section_title("How it works"), unsafe_allow_html=True)
    st.markdown(ui.pipeline_steps(), unsafe_allow_html=True)
    st.markdown(
        """
- **Text model** — EMNIST Balanced CNN (47 classes: digits, capitals, some lowercase),
  89.4% test accuracy; trained by `training/train_text_cnn.py`.
- **Math model** — CNN trained on CROHME (OffHME) symbols: digits, `+ − = ×`, brackets,
  letters, `√ ∑ ∫ ≤ ≥ ∞ ± α θ π` and more (90 classes), 90.9% test accuracy.
- **Mixed mode** reads each symbol with the text model and asks the math model only when
  the text model is unsure (below 60 %), e.g. for `=` or `÷`.
- The app reaches the models only through the team's shared `run_pipeline`
  (`support/pipeline.py`). It preprocesses every symbol the same way: grayscale,
  threshold, crop to the ink, centre, resize to 28×28, white ink on black.

**What it cannot do (yet)**
- Read several lines at once — crop one line at a time.
- Fractions, powers, roots, matrices or other 2-D layouts.
- Joined-up (cursive) letters: touching letters are read as one symbol.
"""
    )
    status = model_status()
    if status["text"]:
        st.success("Text model: trained EMNIST CNN found (`models/character_model.keras`).")
    else:
        st.warning("Text model: no trained EMNIST model yet, so text mode uses the digit-template "
                   "fallback. Train it with `python training/train_model.py --variant balanced --epochs 12`.")
    if status["math"]:
        st.success("Math model: CROHME CNN found (`models/math_symbol_cnn.pt`).")
    else:
        st.warning("Math model: `models/math_symbol_cnn.pt` is not on this computer, so math and "
                   "mixed mode cannot read math symbols. See `models/README.md`.")


# ---------------------------------------------------------------------- page
def sidebar() -> None:
    with st.sidebar:
        st.markdown("### ✎ Tips for a clean photo")
        st.markdown(
            "- Dark pen on white paper, or chalk on a dark board\n"
            "- Fill the frame; avoid shadows across the page\n"
            "- Leave a little space between symbols\n"
            "- One line per decode"
        )
        st.divider()
        st.caption("CSE445 · North South University")
        st.caption("Ahnaf · Sonali · Imtiaz · Muntaha")


def main() -> None:
    st.set_page_config(page_title="Chalk & Ink — handwriting decoder", page_icon="✎", layout="wide")
    init_state()
    st.markdown(ui.load_css(), unsafe_allow_html=True)
    sidebar()
    st.markdown(ui.hero(), unsafe_allow_html=True)
    st.markdown(ui.scenario_cards(), unsafe_allow_html=True)

    decode, check, log, about = st.tabs(["Decode notes", "Check my handwriting", "Correction log", "How it works"])
    with decode:
        decode_tab()
    with check:
        check_tab()
    with log:
        log_tab()
    with about:
        about_tab()


if get_script_run_ctx(suppress_warning=True) is not None:
    main()
