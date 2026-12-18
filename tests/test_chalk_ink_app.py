"""System tests: drive the real Chalk & Ink app (chalk_ink.py) like a user would.

The models are replaced by a stand-in for ``run_pipeline`` so the tests run
without trained model files. Everything else is real: sample files, PDF
rendering, cropping, segmentation, the decoder, the correction log and the
page itself.
"""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "chalk_ink.py")


def fake_pipeline(image, mode):
    """Answer like the real recognizers: text → {"text"}, math → {"label"}."""
    if mode == "text":
        return {"text": "A", "confidence": 0.91}
    return {"label": "+", "confidence": 0.42}


def missing_model(image, mode):
    raise FileNotFoundError("character model is unavailable. Train a model first.")


@pytest.fixture
def app(monkeypatch):
    monkeypatch.setattr("support.note_decoder.run_pipeline", fake_pipeline)
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    assert not at.exception
    return at


def all_markdown(at: AppTest) -> str:
    return "\n".join(str(element.value) for element in at.markdown)


def button(at: AppTest, label: str):
    matches = [b for b in at.button if b.label == label]
    assert matches, f"no button labelled {label!r}; have {[b.label for b in at.button]}"
    return matches[0]


def open_sample(at: AppTest, name: str) -> None:
    at.radio(key="decode-source").set_value("Try a sample").run()
    at.selectbox(key="decode-sample").set_value(name).run()
    assert not at.exception


def test_app_starts_with_all_sections(app):
    assert [tab.label for tab in app.tabs] == ["Decode notes", "Check my handwriting", "Correction log", "How it works"]
    page = all_markdown(app)
    assert "Chalk&nbsp;&amp;&nbsp;Ink" in page
    assert "Decode notes" in page and "Check my handwriting" in page


def test_decode_a_pdf_page_from_teachers_notes(app):
    open_sample(app, "Teacher's notes — PDF, 2 pages")
    assert app.select_slider[0].label == "Page"  # the PDF has two pages
    button(app, "✎ Decode").click().run()
    assert not app.exception
    page = all_markdown(app)
    assert "What the model read" in page
    assert "sym-card" in page and "result-board" in page
    # The equation sample opens in math mode, so the fake math model answers.
    assert "chalk-line\">+" in page


def test_chalkboard_photo_is_detected(app):
    open_sample(app, "Chalkboard photo — 7 × 8 = 56")
    button(app, "✎ Decode").click().run()
    assert not app.exception
    assert any("Chalkboard detected" in str(c.value) for c in app.caption)


def test_math_mode_shows_latex(app):
    open_sample(app, "A student's word — HELLO")
    app.radio(key=[r.key for r in app.radio if r.key and r.key.startswith("mode-")][0]).set_value("math").run()
    button(app, "✎ Decode").click().run()
    assert not app.exception
    assert app.latex, "math mode should render the line as LaTeX"


def test_single_symbol_toggle_reads_whole_selection(app):
    open_sample(app, "A student's word — HELLO")
    app.toggle[0].set_value(True).run()
    button(app, "✎ Decode").click().run()
    assert all_markdown(app).count('class="sym-card') == 1


def test_saving_fixes_fills_the_correction_log(app):
    open_sample(app, "A student's word — HELLO")
    button(app, "✎ Decode").click().run()
    button(app, "✓ Save to correction log").click().run()
    assert not app.exception
    assert len(app.session_state["corrections"]) == 5  # H E L L O
    labels = [metric.label for metric in app.metric]
    assert {"Symbols logged", "Fixed by users", "Model agreed"} <= set(labels)


def test_handwriting_check_gives_a_verdict(app):
    app.text_input(key="check-intended").input("A").run()
    app.radio(key="check-source").set_value("Try a sample").run()
    button(app, "Check it ✓").click().run()
    assert not app.exception
    page = all_markdown(app)
    assert "CLEAR" in page and "score-badge" in page
    assert app.session_state["checks"][0]["verdict"] == "clear"


def test_handwriting_check_flags_a_mismatch(app):
    app.text_input(key="check-intended").input("H").run()
    app.radio(key="check-source").set_value("Try a sample").run()
    button(app, "Check it ✓").click().run()
    assert "TRY AGAIN" in all_markdown(app)


def test_check_button_waits_for_input(app):
    assert button(app, "Check it ✓").disabled


def test_missing_model_is_explained_not_crashed(monkeypatch):
    monkeypatch.setattr("support.note_decoder.run_pipeline", missing_model)
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    open_sample(at, "A student's word — HELLO")
    button(at, "✎ Decode").click().run()
    assert not at.exception
    assert any("model is missing" in str(e.value) for e in at.error)
    assert any("models/README.md" in str(i.value) for i in at.info)


def test_switching_documents_clears_old_results(app):
    open_sample(app, "A student's word — HELLO")
    button(app, "✎ Decode").click().run()
    assert "What the model read" in all_markdown(app)
    app.selectbox(key="decode-sample").set_value("Chalkboard photo — 7 × 8 = 56").run()
    assert "What the model read" not in all_markdown(app)


def test_case_only_difference_is_not_logged_as_a_fix(app):
    app.text_input(key="check-intended").input("a").run()  # the fake model answers "A"
    app.radio(key="check-source").set_value("Try a sample").run()
    button(app, "Check it ✓").click().run()
    entry = app.session_state["corrections"][0]
    assert entry.predicted == "A" and not entry.was_wrong


def test_missing_model_message_hides_the_local_folder(monkeypatch):
    repo = Path(APP).parent
    checkpoint = repo / "models" / "math_symbol_cnn.pt"

    def missing_math_model(image, mode):
        raise FileNotFoundError(f"Math recognition model not found at {checkpoint}.")

    monkeypatch.setattr("support.note_decoder.run_pipeline", missing_math_model)
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    open_sample(at, "A student's word — HELLO")
    button(at, "✎ Decode").click().run()
    message = " ".join(str(e.value) for e in at.error)
    assert "math_symbol_cnn.pt" in message
    assert str(repo) not in message


def test_how_it_works_reports_each_model_honestly(monkeypatch):
    monkeypatch.setattr("support.recognizer.character_model_available", lambda: False)
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    assert not at.exception
    warnings = " ".join(str(w.value) for w in at.warning)
    successes = " ".join(str(s.value) for s in at.success)
    assert "Text model" in warnings and "digit-template fallback" in warnings
    math_installed = (Path(APP).parent / "models" / "math_symbol_cnn.pt").is_file()
    assert ("Math model" in successes) == math_installed
    assert ("Math model" in warnings) == (not math_installed)
    assert "math_symbol_model.keras" not in warnings + successes
