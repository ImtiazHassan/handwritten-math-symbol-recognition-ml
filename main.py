"""Streamlit application for handwritten text and symbol recognition."""

from io import BytesIO

from PIL import Image
import streamlit as st

from support.pipeline import run_pipeline


st.set_page_config(page_title="Handwritten Recognition", page_icon="✎", layout="centered")
st.title("Handwritten Recognition")

mode = st.radio("Recognition mode", ["Text", "Math"], horizontal=True)
uploaded_file = st.file_uploader("Upload a handwriting image", type=["png", "jpg", "jpeg", "bmp"])

if uploaded_file:
    image = Image.open(BytesIO(uploaded_file.getvalue())).convert("RGB")
    st.image(image, caption="Uploaded image", use_container_width=True)

    if st.button("Recognize", type="primary"):
        try:
            result = run_pipeline(image, mode.lower())
            key = "text" if mode == "Text" else "label"
            prediction = result[key]
            confidence = result["confidence"]

            st.success(f"Prediction: **{prediction}**")
            st.metric("Confidence", f"{confidence:.1%}")

            corrected = st.text_input("Correct prediction", value=str(prediction))
            if corrected != str(prediction):
                st.caption(f"Corrected value: {corrected}")
        except (FileNotFoundError, RuntimeError, ValueError) as error:
            st.error(str(error))
else:
    st.info("Upload an isolated handwritten character or symbol to begin.")
