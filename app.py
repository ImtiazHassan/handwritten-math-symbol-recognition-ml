"""InkMind AI - Streamlit frontend for handwritten recognition."""

from __future__ import annotations

import importlib
import html
import inspect
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import streamlit as st
from PIL import Image, ImageOps


ROOT = Path(__file__).resolve().parent
CSS_PATH = ROOT / "styles" / "style.css"
DEMO_IMAGE_PATH = (
    ROOT
    / "data"
    / "processed"
    / "offhme_symbols"
    / "images"
    / "000000.png"
)
DEMO_LABEL = "2"
MAX_FILE_SIZE_MB = 10
ALLOWED_TYPES = ("png", "jpg", "jpeg")


# Math labels are LaTeX names in the dataset; show the symbol itself.
LATEX_SYMBOLS = {
    r"\alpha": "α", r"\beta": "β", r"\gamma": "γ", r"\Delta": "Δ", r"\mu": "μ",
    r"\phi": "φ", r"\pi": "π", r"\sigma": "σ", r"\theta": "θ", r"\sqrt": "√",
    r"\sum": "∑", r"\int": "∫", r"\infty": "∞", r"\times": "×", r"\pm": "±",
    r"\leq": "≤", r"\geq": "≥", r"\lt": "<", r"\gt": ">", r"\in": "∈",
    r"\rightarrow": "→", r"\ldots": "…", r"\prime": "′", r"\{": "{", r"\}": "}",
    "COMMA": ",",
}


def load_css() -> None:
    if CSS_PATH.is_file():
        st.markdown(f"<style>{CSS_PATH.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


def optional_import(module_name: str) -> Any | None:
    try:
        return importlib.import_module(module_name)
    except (ImportError, ModuleNotFoundError):
        return None


@st.cache_resource
def get_backends() -> dict[str, Any]:
    src = optional_import("src")
    pipeline = optional_import("support.pipeline")
    support = {
        "preprocessing": optional_import("support.preprocessing"),
        "text": optional_import("support.text_recognizer"),
        "math": optional_import("support.math_recognizer"),
    }

    src_preprocess = optional_import("src.preprocessing") if src else None
    src_recognizer = optional_import("src.recognizer") if src else None
    src_math = optional_import("src.math_recognizer") if src else None

    return {
        "pipeline": getattr(pipeline, "run_pipeline", None),
        "preprocess": getattr(src_preprocess, "preprocess_image", None)
        if src_preprocess
        else getattr(support["preprocessing"], "preprocess_image", None),
        "text": getattr(src_recognizer, "predict_character", None)
        if src_recognizer
        else getattr(support["text"], "predict_character", None),
        "math": getattr(src_math, "predict_symbol", None)
        if src_math
        else getattr(support["math"], "recognize_math", None),
    }


def math_model_status() -> tuple[str, str]:
    module = optional_import("support.math_recognizer")
    if module is None or not callable(getattr(module, "recognize_math", None)):
        return "Unavailable", "is-unavailable"

    model_path = getattr(module, "MODEL_PATH", None)
    if model_path is None or not Path(model_path).is_file():
        return "Model file missing", "is-unavailable"

    return "Checkpoint present", "is-ready"


def text_model_status() -> str:
    module = optional_import("support.text_recognizer")
    model_path = getattr(module, "MODEL_PATH", None) if module else None
    if model_path is None or not Path(model_path).is_file():
        return "Model file missing"
    return "EMNIST CNN"


def measured_results(name: str) -> dict[str, str]:
    """Test accuracy and class count saved by the training script (results/*.json)."""
    path = ROOT / "results" / name
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    out = {}
    if "test_accuracy" in data:
        out["accuracy"] = f"{100 * float(data['test_accuracy']):.2f}%"
    if "classes" in data:
        out["classes"] = f"{len(data['classes'])} classes"
    elif "dataset" in data and "47" in str(data["dataset"]):
        out["classes"] = "47 classes"
    return out


def pil_to_rgb(image: Image.Image) -> Image.Image:
    return ImageOps.exif_transpose(image).convert("RGB")


def validate_upload(uploaded_file: Any) -> tuple[bool, str]:
    if uploaded_file is None:
        return False, "Please upload a PNG, JPG, or JPEG image."

    extension = uploaded_file.name.rsplit(".", 1)[-1].lower()
    if extension not in ALLOWED_TYPES:
        return False, "Unsupported file type. Choose a PNG, JPG, or JPEG image."

    if uploaded_file.size > MAX_FILE_SIZE_MB * 1024 * 1024:
        return False, f"Image is larger than {MAX_FILE_SIZE_MB} MB."

    try:
        with Image.open(uploaded_file) as probe:
            probe.verify()
        with Image.open(uploaded_file) as opened:
            width, height = opened.size
            if width < 8 or height < 8:
                return False, "Image is too small. Please upload an image at least 8 x 8 pixels."
            if width > 8000 or height > 8000:
                return False, "Image is too large. Please upload an image smaller than 8000 pixels per side."
    except Exception as exc:
        return False, f"The uploaded file is not a valid image: {exc}"

    uploaded_file.seek(0)
    return True, ""


def local_preprocess(image: Image.Image, size: int = 28) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Preview images built with the same code the models use (support/preprocessing.py).

    Returns (grayscale, threshold mask, recognizer-ready size x size array).
    Raises ValueError when no handwriting is found.
    """
    from support import preprocessing as prep

    rgb = pil_to_rgb(image)
    gray = prep.shrink_large(prep.load_grayscale(rgb))
    flat = prep.flatten_lighting(gray)
    work = flat if flat is not None else prep.make_dark_ink(gray)
    mask = prep.to_ink_mask(work, prep.otsu_threshold(work))
    if flat is not None and mask.any():
        mask = prep.remove_specks(mask)
    threshold = (mask * 255).astype(np.uint8)
    processed = prep.preprocess_image(rgb, size)
    return gray, threshold, processed


def run_backend_preprocess(image: Image.Image, size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Like local_preprocess, but never raises: a blank preview instead of an error."""
    try:
        return local_preprocess(image, size)
    except (ValueError, TypeError):
        gray = np.asarray(pil_to_rgb(image).convert("L"))
        return gray, np.zeros_like(gray), np.zeros((size, size), dtype=np.float32)


def normalize_result(result: Any, mode: str) -> dict[str, Any]:
    if isinstance(result, dict):
        prediction = result.get("prediction", result.get("label", result.get("text")))
        confidence = result.get("confidence")
    else:
        prediction = getattr(result, "character", getattr(result, "label", None))
        confidence = getattr(result, "confidence", None)

    if prediction is None:
        raise ValueError("The recognition backend returned no prediction.")
    if isinstance(prediction, np.generic):
        prediction = prediction.item()
    prediction = str(prediction)
    prediction = LATEX_SYMBOLS.get(prediction, prediction)

    normalized_confidence = None
    if confidence is not None:
        try:
            normalized_confidence = float(confidence)
            if normalized_confidence > 1.0:
                normalized_confidence /= 100.0
            normalized_confidence = min(max(normalized_confidence, 0.0), 1.0)
        except (TypeError, ValueError):
            normalized_confidence = None

    return {
        "prediction": prediction,
        "confidence": normalized_confidence,
        "mode": mode,
    }


def trained_text_model() -> bool:
    """True when text mode uses the trained EMNIST model instead of templates."""
    module = optional_import("support.text_recognizer")
    check = getattr(module, "character_model_available", None)
    try:
        return bool(check()) if callable(check) else False
    except Exception:
        return False


def score_label(mode: str) -> str:
    return "Model confidence"


def copy_result_button_html(prediction: str) -> str:
    copied_text = html.escape(json.dumps(str(prediction), ensure_ascii=False), quote=True)
    return f"""
        <button style="width:100%;height:44px;border:1px solid rgba(255,151,255,.5);
        border-radius:10px;background:linear-gradient(110deg,#a709db,#d21cff 55%,#9238ff);
        color:#fff;font-weight:700;cursor:pointer"
        type="button" onclick="navigator.clipboard.writeText({copied_text})">
        Copy result</button>
    """


def recognize(image: Image.Image, mode: str) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    if mode == "sentence":
        from support.sentence_recognizer import recognize_sentence

        rgb = pil_to_rgb(image)
        gray = np.asarray(rgb.convert("L"))
        _, threshold = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return normalize_result({"text": recognize_sentence(rgb)}, mode), threshold, gray

    size = 28
    gray, threshold, processed = run_backend_preprocess(image, size)

    backends = get_backends()
    pipeline = backends["pipeline"]
    if pipeline is not None:
        try:
            raw_result = pipeline(image, mode)
            return normalize_result(raw_result, mode), threshold, processed
        except (FileNotFoundError, ImportError, ModuleNotFoundError) as exc:
            raise RuntimeError(
                "The recognition model is missing or unavailable. "
                "Please verify that the trained model files are present."
            ) from exc

    if mode == "text":
        function = backends["text"]
        if function is None:
            raise RuntimeError("Text recognition backend is unavailable.")
    else:
        function = backends["math"]
        if function is None:
            raise RuntimeError("Mathematical symbol backend is unavailable.")

    try:
        raw_result = function(processed)
    except Exception as exc:
        if isinstance(exc, (FileNotFoundError, ImportError, ModuleNotFoundError)):
            raise RuntimeError(
                "The recognition model is missing or unavailable. "
                "Please verify that the trained model files are present."
            ) from exc
        raise

    return normalize_result(raw_result, mode), threshold, processed


def clear_workflow() -> None:
    st.session_state.result = None
    st.session_state.uploaded = None
    st.session_state.threshold = None
    st.session_state.processed = None
    st.session_state.pop("sentence_correction", None)
    st.session_state.uploader_key += 1


def render_empty_state() -> None:
    st.markdown(
        """
        <div class="empty-state">
          <div class="empty-icon">✦</div>
          <h3>Ready to recognize</h3>
          <p>Upload a clear, isolated handwritten character or symbol to begin.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_result(result: dict[str, Any], original: Image.Image, processed: np.ndarray) -> None:
    st.markdown('<div class="section-heading"><span>Recognition result</span></div>', unsafe_allow_html=True)
    left, right = st.columns([1.35, 1], gap="large")
    with left:
        prediction = html.escape(str(result["prediction"]))
        score_title = score_label(result["mode"])
        score = result["confidence"]
        score_text = (
            f"<p class='confidence-label'>{score_title} <strong>{score:.1%}</strong></p>"
            if score is not None
            else "<p class='confidence-label'>Score not provided by the backend</p>"
        )
        result_label = (
            "sentence" if result["mode"] == "sentence"
            else "character" if result["mode"] == "text"
            else "symbol"
        )
        score_text = (
            "<p class='confidence-label'>Review the transcription; no calibrated sentence confidence is available.</p>"
            if result["mode"] == "sentence"
            else score_text
        )
        result_card_class = "result-card sentence-result" if result["mode"] == "sentence" else "result-card"
        st.markdown(
            f"""
            <div class="{result_card_class}">
              <p class="result-label">Recognized {result_label}</p>
              <div class="result-value">{prediction}</div>
              {score_text}
            </div>
            """,
            unsafe_allow_html=True,
        )
        if result["mode"] == "sentence":
            st.session_state.setdefault("sentence_correction", result["prediction"])
            st.text_area("Review or correct the sentence", key="sentence_correction")
            st.download_button(
                "Download transcription",
                st.session_state.sentence_correction.encode("utf-8"),
                file_name="handwritten_sentence.txt",
                mime="text/plain",
                key="download_sentence",
            )
        if score is not None:
            st.progress(score)

    with right:
        mode_label = {
            "text": "Handwritten Text",
            "sentence": "English Sentence",
            "math": "Mathematical Symbol",
        }[result["mode"]]
        st.markdown(f"<div class='mode-chip'>{mode_label}</div>", unsafe_allow_html=True)
        st.markdown("**Original**")
        st.image(original, width="stretch")
        if result["mode"] == "sentence":
            st.markdown("**Grayscale line (full line retained)**")
            st.image(processed, width="stretch")
        else:
            st.markdown("**Processed**")
            display = np.clip(processed * 255.0, 0, 255).astype(np.uint8)
            st.image(display, width="stretch")

    if st.button("Clear result", key="result_card_clear", width="stretch"):
        st.session_state.result = None
        st.session_state.pop("sentence_correction", None)
        st.rerun()


def init_state() -> None:
    st.session_state.setdefault("page", "Recognition")
    st.session_state.setdefault("uploader_key", 0)
    st.session_state.setdefault("uploaded", None)
    st.session_state.setdefault("result", None)
    st.session_state.setdefault("threshold", None)
    st.session_state.setdefault("processed", None)


def top_navigation() -> None:
    logo = ROOT / "assets" / "logo.png"
    brand_column, navigation_column = st.columns([1.2, 2.2])
    with brand_column:
        logo_column, name_column = st.columns([0.42, 1.2])
        with logo_column:
            if logo.is_file():
                st.image(str(logo), width=42)
        with name_column:
            st.markdown('<div class="brand">InkMind <span>AI</span></div>', unsafe_allow_html=True)
    with navigation_column:
        page = st.radio(
            "Navigation",
            ["Recognition", "How to use", "About"],
            index=["Recognition", "How to use", "About"].index(st.session_state.page),
            label_visibility="collapsed",
            horizontal=True,
            key="page_navigation",
        )
    st.session_state.page = page
    st.markdown('<div class="topbar-divider"></div>', unsafe_allow_html=True)


def recognition_page() -> None:
    model_status, model_status_class = math_model_status()
    text_status = text_model_status()
    math_results = measured_results("math_model_evaluation.json")
    text_results = measured_results("text_model_evaluation.json")
    st.markdown(
        """
        <div class="hero">
          <div class="hero-orbit hero-orbit-left"></div>
          <div class="hero-orbit hero-orbit-right"></div>
          <div class="hero-content">
            <p class="hero-pill"><span>✦</span> HANDWRITING, UNDERSTOOD</p>
            <h1>Write it.<br><span>We’ll recognize it.</span></h1>
            <p class="subtitle">Meet InkMind AI — explore how machine-learning models interpret handwritten characters and math symbols.</p>
            <div class="hero-tags"><span>TEXT RECOGNITION</span><i>·</i><span>MATH SYMBOLS</span><i>·</i><span>ML POWERED</span></div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        f"""
        <div class="model-status-strip">
          <div class="model-status-main">
            <span class="status-dot {model_status_class}"></span>
            <div>
              <p>MODEL STATUS</p>
              <strong>Math {model_status}</strong>
            </div>
          </div>
          <div class="model-status-stat">
            <p>MATH TEST ACCURACY</p>
            <strong>{math_results.get("accuracy", "—")}</strong>
          </div>
          <div class="model-status-stat">
            <p>MATH LABELS</p>
            <strong>{math_results.get("classes", "—")}</strong>
          </div>
          <div class="model-status-stat">
            <p>TEXT MODEL · TEST ACCURACY</p>
            <strong>{text_status} · {text_results.get("accuracy", "—")}</strong>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        <div class="workspace-intro">
          <div><p class="eyebrow">YOUR AI WORKSPACE</p><h2>Recognition studio</h2></div>
          <p>Upload a sample, choose a mode, and explore how the model reads your writing.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    left, right = st.columns([1.08, 0.92], gap="large")

    with left:
        st.markdown('<div class="section-heading"><span>1 · Upload or draw</span></div>', unsafe_allow_html=True)
        source = st.radio(
            "Input",
            options=["upload", "draw"],
            format_func=lambda value: "Upload image" if value == "upload" else "Draw",
            horizontal=True,
            label_visibility="collapsed",
            key="input_source",
        )
        if source == "draw":
            st.caption("Write **one** character or symbol in the box, as big as you can.")
            from support.draw_canvas import draw_canvas

            drawing = draw_canvas()
            if drawing is not None and drawing is not st.session_state.get("drawing"):
                st.session_state.drawing = drawing
                st.session_state.result = None
            if drawing is None:
                st.session_state.drawing = None
            st.session_state.uploaded = drawing
        elif st.session_state.get("drawing") is not None:
            # switched back from drawing to upload: forget the drawing
            st.session_state.drawing = None
            st.session_state.uploaded = None
            st.session_state.result = None

        uploaded = None
        if source == "upload":
            uploaded = st.file_uploader(
                "Choose a PNG, JPG, or JPEG image",
                type=list(ALLOWED_TYPES),
                key=f"uploader_{st.session_state.uploader_key}",
                label_visibility="collapsed",
            )

        if uploaded is not None:
            valid, message = validate_upload(uploaded)
            if not valid:
                st.error(message)
                st.session_state.uploaded = None
            else:
                uploaded.seek(0)
                image = pil_to_rgb(Image.open(uploaded))
                st.session_state.uploaded = image

        image = st.session_state.uploaded
        if source == "draw":
            pass  # the drawing box is the preview
        elif image is not None:
            preview_col, details_col = st.columns([1.2, 1])
            with preview_col:
                st.image(image, width="stretch")
            with details_col:
                st.markdown("**Image ready**")
                st.caption(f"{image.width} × {image.height} px")
                st.caption(f"RGB · {image.mode}")
                st.caption("Max file size: 10 MB")
                if st.button("Replace / remove", width="stretch"):
                    clear_workflow()
                    st.rerun()
        else:
            st.markdown(
                """
                <div class="upload-empty">
                  <div class="upload-icon">↑</div>
                  <p><b>Drop an image here</b></p>
                  <p>PNG, JPG or JPEG · up to 10 MB</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if DEMO_IMAGE_PATH.is_file():
                st.caption("Want to try it first? Use a bundled math-symbol sample.")
                if st.button(
                    f"Try sample symbol · {DEMO_LABEL}",
                    key="load_demo_sample",
                    width="stretch",
                ):
                    try:
                        with Image.open(DEMO_IMAGE_PATH) as sample:
                            st.session_state.uploaded = pil_to_rgb(sample)
                        st.session_state.result = None
                    except (OSError, ValueError) as exc:
                        st.error(f"Could not load the bundled sample image: {exc}")
                    else:
                        st.rerun()

        st.markdown('<div class="section-heading"><span>2 · Recognition mode</span></div>', unsafe_allow_html=True)
        mode = st.radio(
            "Recognition mode",
            options=["text", "sentence", "math"],
            format_func=lambda value: {
                "text": "Handwritten Text",
                "sentence": "English Sentence",
                "math": "Mathematical Symbol",
            }[value],
            index=0,
            label_visibility="collapsed",
            horizontal=True,
        )
        if mode == "text":
            st.caption(
                "Text mode reads one character: digits 0-9, capital letters A-Z and "
                "the lowercase letters a b d e f g h n q r t (EMNIST Balanced CNN)."
            )
        elif mode == "sentence":
            st.caption(
                "Upload one full handwritten English line. TrOCR reads the line as text; "
                "review its editable transcription because poor handwriting can still be misread."
            )

        recognize_disabled = image is None or (mode == "sentence" and source != "upload")
        if mode == "sentence" and source == "draw":
            st.info("Sentence recognition needs an uploaded line image; the drawing canvas is for one character.")
        if st.button(
            "Recognize Handwriting",
            type="primary",
            width="stretch",
            disabled=recognize_disabled,
        ):
            try:
                with st.spinner("Analyzing handwriting..."):
                    result, threshold, processed = recognize(image, mode)
                st.session_state.result = result
                st.session_state.threshold = threshold
                st.session_state.processed = processed
                if mode == "sentence":
                    st.session_state["sentence_correction"] = result["prediction"]
                else:
                    st.session_state.pop("sentence_correction", None)
            except RuntimeError as exc:
                st.error(str(exc))
                st.session_state.result = None
            except ValueError as exc:
                st.error(str(exc))
                st.session_state.result = None
            except Exception as exc:
                st.error(f"Recognition could not be completed: {exc}")
                st.session_state.result = None

    with right:
        st.markdown('<div class="section-heading"><span>Preprocessing preview</span></div>', unsafe_allow_html=True)
        if image is not None:
            if mode == "sentence":
                gray = np.asarray(image.convert("L"))
                _, threshold = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                preview_a, preview_b = st.columns(2)
                with preview_a:
                    st.markdown("**Original full line**")
                    st.image(image, width="stretch")
                    st.markdown("**Grayscale**")
                    st.image(gray, width="stretch")
                with preview_b:
                    st.markdown("**Threshold preview**")
                    st.image(threshold, width="stretch")
                    st.caption("TrOCR processes the complete line; this preview is not sent as a 28×28 character.")
            else:
                gray, threshold, processed = run_backend_preprocess(image, 28)
                preview_a, preview_b = st.columns(2)
                with preview_a:
                    st.markdown("**Original**")
                    st.image(image, width="stretch")
                    st.markdown("**Grayscale**")
                    st.image(gray, width="stretch")
                with preview_b:
                    st.markdown("**Processed**")
                    processed_view = np.clip(processed * 255.0, 0, 255).astype(np.uint8)
                    st.image(processed_view, width="stretch")
                    st.markdown("**Threshold**")
                    st.image(threshold, width="stretch")
        else:
            render_empty_state()

    st.markdown("---")
    if st.session_state.result is not None:
        render_result(
            st.session_state.result,
            st.session_state.uploaded,
            st.session_state.processed,
        )
    else:
        st.markdown(
            """
            <div class="result-placeholder">
              <span>Recognition output</span>
              <b>—</b>
              <p>Your result will appear here after recognition.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if st.session_state.uploaded is not None:
        col1, col2 = st.columns(2)
        with col1:
            if st.button("Upload another image", width="stretch"):
                clear_workflow()
                st.rerun()
        with col2:
            if st.session_state.result is not None:
                prediction = (
                    st.session_state.get("sentence_correction", st.session_state.result["prediction"])
                    if st.session_state.result["mode"] == "sentence"
                    else st.session_state.result["prediction"]
                )
                st.html(
                    copy_result_button_html(prediction),
                    unsafe_allow_javascript=True,
                )


def instructions_page() -> None:
    st.markdown('<div class="page-title"><p class="eyebrow">QUICK GUIDE</p><h1>How to use InkMind</h1></div>', unsafe_allow_html=True)
    steps = [
        ("1", "Add a photo", "Upload one clear sentence line, character, or symbol."),
        ("2", "Choose a mode", "Use English Sentence, Text, or Math."),
        ("3", "Recognize", "Click Recognize Handwriting to see the prediction."),
        ("4", "Review the result", "Edit sentence text or compare a character/symbol."),
    ]
    cols = st.columns(4)
    for col, (number, title, text) in zip(cols, steps):
        with col:
            st.markdown(
                f"""
                <div class="instruction-card">
                  <div class="instruction-step-number">{number}</div>
                  <div class="instruction-card-title">{title}</div>
                  <p>{text}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("### A few quick tips")
    st.info("Use a clear, single-line image for sentence mode. Its pretrained model downloads on first use and then runs locally.")
    st.warning("Poor or cursive handwriting can still be misread; review sentence transcriptions before copying.")


def about_page() -> None:
    st.markdown(
        """
        <section class="about-hero">
          <div class="about-intro">
            <p class="about-eyebrow">ABOUT INKMIND</p>
            <div class="about-title" role="heading" aria-level="1">
              Handwritten sentences,
              <span>digits and symbols.</span>
            </div>
            <p class="about-lead">Upload a handwritten English line, digit or math symbol. InkMind shows the sentence transcription or single-character prediction with image previews.</p>
            <div class="about-scope"><span></span> One sentence line or one character/symbol per image</div>
          </div>

          <div class="about-flow">
            <div class="about-flow-heading">
              <div>
                <p class="about-flow-label">RECOGNITION FLOW</p>
                <div class="about-flow-subtitle">From image to result</div>
              </div>
              <div class="about-flow-mark">✦</div>
            </div>
            <div class="about-flow-steps">
              <div class="about-flow-step">
                <div class="about-flow-number">01</div>
                <div class="about-flow-copy"><strong>Image</strong><span>A handwritten input</span></div>
              </div>
              <div class="about-flow-step">
                <div class="about-flow-number">02</div>
                <div class="about-flow-copy"><strong>Prepare</strong><span>Ready it for recognition</span></div>
              </div>
              <div class="about-flow-step">
                <div class="about-flow-number">03</div>
                <div class="about-flow-copy"><strong>Prediction</strong><span>See the result and image previews</span></div>
              </div>
            </div>
            <div class="about-flow-footer"><span></span> The original and processed views stay visible.</div>
          </div>
        </section>

        <div class="about-modes">
          <div class="about-modes-heading">
            <div>
              <p class="about-eyebrow">WHAT IT RECOGNIZES</p>
              <div class="about-modes-title" role="heading" aria-level="2">Three recognition modes</div>
            </div>
            <p>Choose the mode that matches your image.</p>
          </div>
          <div class="about-mode-grid">
            <div class="about-mode-card">
              <div class="about-mode-icon">Aa</div>
              <div class="about-mode-copy">
                <p class="about-mode-label">SENTENCE MODE</p>
                <div class="about-mode-title" role="heading" aria-level="3">Handwritten English</div>
                <p>For one complete line; review and edit the transcription.</p>
              </div>
            </div>
            <div class="about-mode-card">
              <div class="about-mode-icon">0–9</div>
              <div class="about-mode-copy">
                <p class="about-mode-label">TEXT MODE</p>
                <div class="about-mode-title" role="heading" aria-level="3">Handwritten digits</div>
                <p>For one handwritten digit at a time.</p>
              </div>
            </div>
            <div class="about-mode-card">
              <div class="about-mode-icon about-mode-icon-symbols">+ −</div>
              <div class="about-mode-copy">
                <p class="about-mode-label">MATH MODE</p>
                <div class="about-mode-title" role="heading" aria-level="3">Mathematical symbols</div>
                <p>For a single symbol supported by the current model.</p>
              </div>
            </div>
          </div>
          <p class="about-scope-note"><span></span> Sentence mode reads one line; multi-line pages and equations are not supported.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.set_page_config(
    page_title="InkMind AI",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="collapsed",
)

init_state()
load_css()
top_navigation()

if st.session_state.page == "Recognition":
    recognition_page()
elif st.session_state.page == "How to use":
    instructions_page()
else:
    about_page()
