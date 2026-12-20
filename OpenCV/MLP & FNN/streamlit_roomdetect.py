"""Streamlit app for bedroom, dining-room, and living-room classification.

Run from the project root:
    streamlit run ".\\OpenCV\\MLP & FNN\\streamlit_roomdetect.py"
"""

from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image


APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "room_detect.keras"
CLASS_NAMES = ["bed_room", "dining_room", "living_room"]

MODEL_INFO = {
    "accuracy": "98.73%",
    "details": "MLP: Flatten -> Dense(512, ReLU) -> Dense(256, ReLU) -> Dense(3, Softmax)",
    "loss": "categorical_crossentropy",
    "optimizer": "Adam",
    "epochs": "1,000",
}

st.set_page_config(page_title="Room Detector", page_icon="🏠", layout="wide")


@st.cache_resource(show_spinner="Loading room detection model...")
def load_model(model_path: str):
    import tensorflow as tf

    return tf.keras.models.load_model(model_path, compile=False)


def preprocess(image: Image.Image) -> np.ndarray:
    """Match notebook preprocessing: OpenCV BGR, 64x64, /255."""
    rgb = image.convert("RGB").resize((64, 64))
    bgr = np.asarray(rgb, dtype=np.float32)[:, :, ::-1]
    return np.expand_dims(bgr / 255.0, axis=0)


st.title("Room Detector")
st.caption("Upload a room image and get a prediction.")

with st.sidebar:
    st.header("Model details")
    st.metric("Reported accuracy", MODEL_INFO["accuracy"])
    st.write(MODEL_INFO["details"])
    st.divider()
    st.write(f"**Loss:** {MODEL_INFO['loss']}")
    st.write(f"**Optimizer:** {MODEL_INFO['optimizer']}")
    st.write(f"**Epochs:** {MODEL_INFO['epochs']}")
    st.write("**Classes:** bed_room, dining_room, living_room")
    # st.caption("The notebook trained on the full dataset before evaluation, so this accuracy may be optimistic.")

if not MODEL_PATH.exists():
    st.error(f"Model file not found: `{MODEL_PATH.name}`")
    st.stop()

uploaded_file = st.file_uploader(
    "Upload a bedroom, dining room, or living room image",
    type=["jpg", "jpeg", "png", "webp", "avif"],
)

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
                model = load_model(str(MODEL_PATH))
                probabilities = model.predict(preprocess(image), verbose=0)[0]
            class_index = int(np.argmax(probabilities))
            label = CLASS_NAMES[class_index]
            confidence = float(probabilities[class_index])
            st.success(f"Prediction: **{label}**")
            st.metric("Confidence", f"{confidence * 100:.2f}%")
            st.progress(int(confidence * 100))
            st.caption(" | ".join(
                f"{name}: {score * 100:.2f}%"
                for name, score in zip(CLASS_NAMES, probabilities)
            ))
    except Exception as error:
        st.error(f"Image could not be processed: {error}")
