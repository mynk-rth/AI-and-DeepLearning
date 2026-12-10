"""Streamlit app for Rose vs Tulip classification.

Run from the project root:
    streamlit run OpenCV/streamlit_rosetulip.py
"""

from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image


APP_DIR = Path(__file__).resolve().parent
KERAS_MODEL_PATH = APP_DIR / "Rose_Tulip_model.keras"
CUSTOM_MODEL_PATH = APP_DIR / "rose_tulip_custom.npz"

MODEL_INFO = {
    "Keras model (.keras)": {
        "path": KERAS_MODEL_PATH,
        "accuracy": "85.18%",
        "details": "Single Dense sigmoid layer (7,501 trainable parameters).",
    },
    "Custom model (.npz)": {
        "path": CUSTOM_MODEL_PATH,
        "accuracy": "58.17%",
        "details": "Manually trained logistic-regression weights and bias.",
    },
}


st.set_page_config(page_title="Rose or Tulip", page_icon="🌷", layout="wide")


@st.cache_resource(show_spinner="Loading Keras model...")
def load_keras_model(model_path: str):
    # Import lazily so the custom .npz option does not need TensorFlow at startup.
    import tensorflow as tf

    return tf.keras.models.load_model(model_path)


@st.cache_data(show_spinner="Loading custom model...")
def load_custom_model(model_path: str):
    with np.load(model_path) as data:
        return data["w"].astype(np.float32), np.float32(data["b"])


def preprocess(image: Image.Image) -> np.ndarray:
    """Match notebook preprocessing: OpenCV BGR, 50x50, flatten, /255."""
    rgb = image.convert("RGB").resize((50, 50))
    bgr = np.asarray(rgb, dtype=np.float32)[:, :, ::-1]
    return (bgr.reshape(1, -1) / 255.0).astype(np.float32)


def predict(features: np.ndarray, selected_model: str) -> float:
    if selected_model == "Keras model (.keras)":
        model = load_keras_model(str(KERAS_MODEL_PATH))
        return float(model.predict(features, verbose=0)[0][0])

    weights, bias = load_custom_model(str(CUSTOM_MODEL_PATH))
    logit = float(features[0] @ weights + bias)
    return float(1.0 / (1.0 + np.exp(-np.clip(logit, -500, 500))))


st.title("🌹 Rose vs 🌷 Tulip Classifier")
st.caption("Upload a flower image, choose a model, and get a prediction.")

with st.sidebar:
    st.header("Model settings")
    selected_model = st.selectbox("Choose a model", list(MODEL_INFO))
    info = MODEL_INFO[selected_model]
    st.divider()
    st.subheader("Selected model details")
    st.metric("Training accuracy", info["accuracy"])
    st.write(info["details"])
    st.divider()
    st.caption("Classes: Rose = 0 · Tulip = 1")

if not MODEL_INFO[selected_model]["path"].exists():
    st.error(f"Model file not found: `{MODEL_INFO[selected_model]['path'].name}`")
    st.stop()

uploaded_file = st.file_uploader("Upload a rose or tulip image", type=["jpg", "jpeg", "png"])

if uploaded_file is None:
    st.info("Choose an image to begin.")
else:
    try:
        image = Image.open(uploaded_file)
        image.load()
        left, right = st.columns([1, 1])
        with left:
            st.image(image, caption="Uploaded image", use_container_width=True)
        with right:
            with st.spinner("Predicting..."):
                tulip_probability = predict(preprocess(image), selected_model)
            label = "Tulip 🌷" if tulip_probability >= 0.5 else "Rose 🌹"
            confidence = tulip_probability if tulip_probability >= 0.5 else 1 - tulip_probability
            st.success(f"Prediction: **{label}**")
            st.metric("Confidence", f"{confidence * 100:.2f}%")
            st.progress(int(confidence * 100))
            st.caption(f"Tulip probability: {tulip_probability * 100:.2f}%")
    except Exception as error:
        st.error(f"Image could not be processed: {error}")
