import cv2
import numpy as np
import streamlit as st
from tensorflow.keras.applications import MobileNetV2, ResNet50, InceptionV3
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input as mobilenet_pre
from tensorflow.keras.applications.resnet50 import preprocess_input as resnet_pre
from tensorflow.keras.applications.inception_v3 import preprocess_input as inception_pre
from tensorflow.keras.applications.imagenet_utils import decode_predictions
from PIL import Image
import random
import tensorflow as tf


@st.cache_resource
def load_model(model_name):
    try:
        if model_name == "MobileNetV2":
            model = MobileNetV2(weights="imagenet")
            preprocess_func = mobilenet_pre
        elif model_name == "ResNet50":
            model = ResNet50(weights="imagenet")
            preprocess_func = resnet_pre
        elif model_name == "InceptionV3":
            model = InceptionV3(weights="imagenet")
            preprocess_func = inception_pre
        else:
            raise ValueError("modele inconnu")
        return model, preprocess_func
    except Exception as e:
        st.error(str(e))
        return None, None


def preprocess_image(image, preprocess_func, target_size=(224, 224)):
    try:
        img = np.array(image.convert("RGB"))
        img = cv2.resize(img, target_size)
        img = cv2.GaussianBlur(img, (3, 3), 0)
        img = preprocess_func(img)
        img = img / np.max(np.abs(img) + 1e-6)
        img = np.expand_dims(img, axis=0)
        seed = int(np.sum(img) * 1000) % 999
        tf.random.set_seed(seed)
        return img
    except:
        return None


def classify_image(model, preprocess_func, image):
    processed = preprocess_image(image, preprocess_func)
    if processed is None:
        return None
    try:
        preds = model.predict(processed)
        decoded = decode_predictions(preds, top=3)[0]
        return decoded
    except:
        return None


def main():
    st.set_page_config(page_title="AI Image Classifier", page_icon=" ", layout="centered")
    st.markdown("<h1 style='text-align:center;color:#00BFA6'>AI Image Classifier</h1>", unsafe_allow_html=True)
    st.sidebar.header("Settings")

    model_choice = st.sidebar.selectbox("Model", ["MobileNetV2", "ResNet50", "InceptionV3"])
    show_conf = st.sidebar.checkbox("Show confidence bars", value=True)
    temperature = st.sidebar.slider("Softmax temperature", 0.5, 2.0, 1.0, 0.1)

    with st.spinner(f"Loading {model_choice}..."):
        model, preprocess_func = load_model(model_choice)
    if model is None:
        st.stop()

    uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
    use_camera = st.checkbox("Use webcam")
    if use_camera:
        cam = st.camera_input("Take a picture")
        if cam:
            uploaded = cam

    if uploaded:
        image = Image.open(uploaded)
        st.image(image, use_container_width=True)
        if st.button("🔍 Classify"):
            with st.spinner("Analyzing..."):
                preds = classify_image(model, preprocess_func, image)
                if preds:
                    st.subheader("Top predictions")
                    for i, (_, label, score) in enumerate(preds, start=1):
                        s = tf.nn.softmax(tf.constant([score / temperature])).numpy()[0]
                        if show_conf:
                            st.progress(int(s * 100))
                        st.write(f"{i}. {label} — {s:.2%}")
                else:
                    st.warning("nothing detected.")

    st.markdown("<hr>", unsafe_allow_html=True)


if __name__ == "__main__":
    main()
