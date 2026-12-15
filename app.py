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
MAX_FILE_SIZE_MB = 10
ALLOWED_TYPES = ("png", "jpg", "jpeg")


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
    support = {
        "preprocessing": optional_import("support.preprocessing"),
        "text": optional_import("support.text_recognizer"),
        "math": optional_import("support.math_recognizer"),
    }

    src_preprocess = optional_import("src.preprocessing") if src else None
    src_recognizer = optional_import("src.recognizer") if src else None
    src_math = optional_import("src.math_recognizer") if src else None

    return {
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
    """Create grayscale and threshold previews, plus a recognizer-ready 28x28 array."""
    rgb = pil_to_rgb(image)
    gray = cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2GRAY)
    gray = np.ascontiguousarray(gray)

    pixels = gray.astype(np.float32)
    corner_side = max(1, min(gray.shape) // 10)
    corners = np.concatenate(
        (
            pixels[:corner_side, :corner_side].ravel(),
            pixels[:corner_side, -corner_side:].ravel(),
            pixels[-corner_side:, :corner_side].ravel(),
            pixels[-corner_side:, -corner_side:].ravel(),
        )
    )
    background = float(np.median(corners))
    if background > 127.0:
        ink_strength = np.clip(background - pixels, 0.0, 255.0)
    else:
        ink_strength = np.clip(pixels - background, 0.0, 255.0)

    thresholded = np.where(ink_strength > 24, 255, 0).astype(np.uint8)
    coords = cv2.findNonZero(thresholded)
    if coords is None:
        raise ValueError("No visible handwriting was detected in the image.")
    x, y, width, height = cv2.boundingRect(coords)
    crop = np.rint(ink_strength[y : y + height, x : x + width]).astype(np.uint8)

    side = max(width, height)
    square = np.zeros((side, side), dtype=np.uint8)
    y_offset = (side - height) // 2
    x_offset = (side - width) // 2
    square[y_offset : y_offset + height, x_offset : x_offset + width] = crop
    resized = cv2.resize(square, (size, size), interpolation=cv2.INTER_LANCZOS4)

    processed = (resized.astype(np.float32) / 255.0)
    return gray, thresholded, processed


def run_backend_preprocess(image: Image.Image, size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    gray, threshold, fallback = local_preprocess(image, size)
    backend = get_backends()["preprocess"]
    if backend is None:
        return gray, threshold, fallback

    try:
        signature = inspect.signature(backend)
        if len(signature.parameters) >= 2:
            result = backend(image, size)
        else:
            result = backend(image)
    except TypeError:
        try:
            result = backend(image)
        except Exception:
            return gray, threshold, fallback
    except Exception:
        return gray, threshold, fallback

    if isinstance(result, np.ndarray):
        processed = result
    elif isinstance(result, Image.Image):
        if getattr(backend, "__module__", "") == "support.preprocessing" and result is image:
            return gray, threshold, fallback
        processed = np.asarray(result.convert("L"), dtype=np.float32)
        if processed.max() > 1:
            processed /= 255.0
    else:
        return gray, threshold, fallback

    if processed.shape != (size, size):
        try:
            processed = cv2.resize(
                np.asarray(processed, dtype=np.float32),
                (size, size),
                interpolation=cv2.INTER_AREA,
            )
        except Exception:
            return gray, threshold, fallback

    if processed.dtype != np.float32:
        processed = processed.astype(np.float32)
    if float(np.max(processed)) > 1.0:
        processed /= 255.0
    return gray, threshold, np.clip(processed, 0.0, 1.0)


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


def recognize(image: Image.Image, mode: str) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    size = 28
    gray, threshold, processed = run_backend_preprocess(image, size)

    backends = get_backends()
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
        st.markdown(
            f"""
            <div class="result-card">
              <p class="result-label">Recognized {("character" if result["mode"] == "text" else "symbol")}</p>
              <div class="result-value">{prediction}</div>
              {"<p class='confidence-label'>Confidence <strong>" + f'{result["confidence"]:.1%}' + "</strong></p>" if result["confidence"] is not None else "<p class='confidence-label'>Confidence not provided by the model</p>"}
            </div>
            """,
            unsafe_allow_html=True,
        )
        if result["confidence"] is not None:
            st.progress(result["confidence"])

    with right:
        st.markdown(
            f"<div class='mode-chip'>{'Handwritten Text' if result['mode'] == 'text' else 'Mathematical Symbol'}</div>",
            unsafe_allow_html=True,
        )
        st.markdown("**Original**")
        st.image(original, use_container_width=True)
        st.markdown("**Processed**")
        display = np.clip(processed * 255.0, 0, 255).astype(np.uint8)
        st.image(display, use_container_width=True)

    if st.button("Clear result", use_container_width=True):
        st.session_state.result = None
        st.rerun()


def init_state() -> None:
    st.session_state.setdefault("page", "Recognition")
    st.session_state.setdefault("uploader_key", 0)
    st.session_state.setdefault("uploaded", None)
    st.session_state.setdefault("result", None)
    st.session_state.setdefault("threshold", None)
    st.session_state.setdefault("processed", None)


def sidebar() -> None:
    logo = ROOT / "assets" / "logo.png"
    if logo.is_file():
        st.sidebar.image(str(logo), width=58)
    st.sidebar.markdown('<div class="brand">InkMind <span>AI</span></div>', unsafe_allow_html=True)
    st.sidebar.caption("CSE445 • Machine Learning")
    st.sidebar.markdown("---")

    page = st.sidebar.radio(
        "Navigation",
        ["Recognition", "How to use", "About"],
        index=["Recognition", "How to use", "About"].index(st.session_state.page),
        label_visibility="collapsed",
    )
    st.session_state.page = page

    st.sidebar.markdown(
        '<div class="sidebar-footer">North South University<br><b>Spring 2026</b></div>',
        unsafe_allow_html=True,
    )


def recognition_page() -> None:
    st.markdown(
        """
        <div class="hero">
          <p class="eyebrow">AI-POWERED RECOGNITION</p>
          <h1>InkMind AI</h1>
          <p class="subtitle">Handwritten Text and Mathematical Symbol Recognition</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    left, right = st.columns([1.08, 0.92], gap="large")

    with left:
        st.markdown('<div class="section-heading"><span>1 · Upload image</span></div>', unsafe_allow_html=True)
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
        if image is not None:
            preview_col, details_col = st.columns([1.2, 1])
            with preview_col:
                st.image(image, use_container_width=True)
            with details_col:
                st.markdown("**Image ready**")
                st.caption(f"{image.width} × {image.height} px")
                st.caption(f"RGB · {image.mode}")
                st.caption("Max file size: 10 MB")
                if st.button("Replace / remove", use_container_width=True):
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

        st.markdown('<div class="section-heading"><span>2 · Recognition mode</span></div>', unsafe_allow_html=True)
        mode = st.radio(
            "Recognition mode",
            options=["text", "math"],
            format_func=lambda value: "Handwritten Text" if value == "text" else "Mathematical Symbol",
            index=0,
            label_visibility="collapsed",
            horizontal=True,
        )

        recognize_disabled = image is None
        if st.button(
            "Recognize Handwriting",
            type="primary",
            use_container_width=True,
            disabled=recognize_disabled,
        ):
            try:
                with st.spinner("Analyzing handwriting..."):
                    result, threshold, processed = recognize(image, mode)
                st.session_state.result = result
                st.session_state.threshold = threshold
                st.session_state.processed = processed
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
            gray, threshold, processed = run_backend_preprocess(image, 28)
            preview_a, preview_b = st.columns(2)
            with preview_a:
                st.markdown("**Original**")
                st.image(image, use_container_width=True)
                st.markdown("**Grayscale**")
                st.image(gray, use_container_width=True)
            with preview_b:
                st.markdown("**Processed**")
                processed_view = np.clip(processed * 255.0, 0, 255).astype(np.uint8)
                st.image(processed_view, use_container_width=True)
                st.markdown("**Threshold**")
                st.image(threshold, use_container_width=True)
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
        col1, col2, col3 = st.columns(3)
        with col1:
            if st.button("Upload another image", use_container_width=True):
                clear_workflow()
                st.rerun()
        with col2:
            if st.session_state.result is not None:
                prediction = st.session_state.result["prediction"]
                copied_text = json.dumps(str(prediction), ensure_ascii=False)
                st.markdown(
                    f"""
                    <button class="copy-button" onclick="navigator.clipboard.writeText({copied_text})">
                      Copy result
                    </button>
                    """,
                    unsafe_allow_html=True,
                )
        with col3:
            if st.session_state.result is not None and st.button("Clear result", use_container_width=True):
                st.session_state.result = None
                st.rerun()


def instructions_page() -> None:
    st.markdown('<div class="page-title"><p class="eyebrow">QUICK GUIDE</p><h1>How to use InkMind</h1></div>', unsafe_allow_html=True)
    steps = [
        ("1", "Upload", "Choose a clear PNG, JPG, or JPEG image."),
        ("2", "Select a mode", "Use Text for characters or Math for symbols."),
        ("3", "Recognize", "The app preprocesses and sends the image to the backend."),
        ("4", "Review", "Inspect the prediction, confidence, original, and processed views."),
    ]
    cols = st.columns(4)
    for col, (number, title, text) in zip(cols, steps):
        with col:
            st.markdown(
                f'<div class="instruction-card"><span>{number}</span><h3>{title}</h3><p>{text}</p></div>',
                unsafe_allow_html=True,
            )

    st.markdown("### Tips for better recognition")
    st.info("Use a plain background, good lighting, and keep the character or symbol isolated and centered.")
    st.warning("This prototype recognizes isolated inputs. It does not yet parse complete words or multi-symbol equations.")


def about_page() -> None:
    st.markdown('<div class="page-title"><p class="eyebrow">ABOUT THE PROJECT</p><h1>Built for clear handwriting</h1></div>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="about-card">
          <h3>InkMind AI</h3>
          <p>A university machine-learning project for recognizing isolated handwritten
          characters and mathematical symbols. The interface presents real backend
          predictions and makes preprocessing stages visible to users.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    left, right = st.columns(2)
    with left:
        st.markdown("### Technology")
        st.markdown("- Python\n- Streamlit\n- Pillow\n- OpenCV\n- NumPy\n- PyTorch")
    with right:
        st.markdown("### Course")
        st.markdown("**CSE445 Machine Learning**\n\nNorth South University, Section 7")

    st.markdown("### Team")
    team = [
        ("Shidratul Muntaha", "2312328042", "Web application and documentation"),
        ("Mohammad Imtiaz Hassan", "2321196642", "Preprocessing and integration"),
        ("Tamanna Islam Sonali", "2312735042", "Mathematical symbol recognition"),
        ("Ahnaf Akib Ahmed", "2312304642", "Handwritten text recognition"),
    ]
    for name, student_id, role in team:
        st.markdown(
            f'<div class="team-row"><div><b>{name}</b><br><span>{role}</span></div><code>{student_id}</code></div>',
            unsafe_allow_html=True,
        )

    st.markdown("### Limitations")
    st.caption(
        "Recognition quality depends on image quality and the trained model's supported classes. "
        "Low-resolution images, cluttered backgrounds, and complex expressions may reduce accuracy."
    )


st.set_page_config(
    page_title="InkMind AI",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded",
)

init_state()
load_css()
sidebar()

if st.session_state.page == "Recognition":
    recognition_page()
elif st.session_state.page == "How to use":
    instructions_page()
else:
    about_page()
