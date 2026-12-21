"""Streamlit UI for the CNN room classifier.

Run from the project root:
    streamlit run ".\\OpenCV\\CNN\\streamlit_roomdetect_cnn.py"
"""

from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image


APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "room_detect_CNN.keras"
CLASS_NAMES = ("bed_room", "dining_room", "living_room")
DISPLAY_NAMES = {
    "bed_room": "Bedroom",
    "dining_room": "Dining room",
    "living_room": "Living room",
}
IMAGE_SIZE = (64, 64)


st.set_page_config(page_title="CNN Room Detector", page_icon="house", layout="wide")


@st.cache_resource(show_spinner="Loading CNN model...")
def load_model(model_path: str):
    """Load the saved Keras model once per Streamlit session."""
    import tensorflow as tf

    return tf.keras.models.load_model(model_path, compile=False)


def preprocess(image: Image.Image) -> np.ndarray:
    """Match the training notebook: resize, BGR channel order, and /255 scaling."""
    rgb = image.convert("RGB").resize(IMAGE_SIZE)
    bgr = np.asarray(rgb, dtype=np.float32)[:, :, ::-1]
    return np.expand_dims(bgr / 255.0, axis=0)


def predict(image: Image.Image) -> np.ndarray:
    model = load_model(str(MODEL_PATH))
    return model.predict(preprocess(image), verbose=0)[0]


st.title("CNN Room Detector")
st.caption("Upload a photo of a bedroom, dining room, or living room to classify it.")

with st.sidebar:
    st.header("Model")
    st.write("CNN: 3 convolution blocks, dense classifier, and dropout")
    st.write("Input: 64 x 64 RGB image")
    st.write("Classes: Bedroom, Dining room, Living room")

if not MODEL_PATH.is_file():
    st.error(f"The model file was not found: `{MODEL_PATH.name}`")
    st.stop()

uploaded_file = st.file_uploader(
    "Choose a room image",
    type=("jpg", "jpeg", "png", "webp", "avif"),
)

if uploaded_file is None:
    st.info("Choose an image to see its room prediction.")
    st.stop()

try:
    image = Image.open(uploaded_file)
    image.load()
except Exception as error:
    st.error(f"The uploaded file is not a readable image: {error}")
    st.stop()

left, right = st.columns(2)
with left:
    st.image(image, caption="Uploaded image", use_container_width=True)

with right:
    try:
        with st.spinner("Classifying image..."):
            probabilities = predict(image)

        winning_index = int(np.argmax(probabilities))
        winning_class = CLASS_NAMES[winning_index]
        confidence = float(probabilities[winning_index])

        st.success(f"Prediction: {DISPLAY_NAMES[winning_class]}")
        st.metric("Confidence", f"{confidence:.1%}")
        st.progress(int(confidence * 100))

        st.subheader("All probabilities")
        for class_name, score in zip(CLASS_NAMES, probabilities):
            st.write(f"{DISPLAY_NAMES[class_name]}: {float(score):.1%}")
            st.progress(int(float(score) * 100))
    except Exception as error:
        st.error(f"Prediction failed: {error}")
