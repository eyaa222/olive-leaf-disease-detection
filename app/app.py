"""Demo: upload a photo of an olive leaf and get a decision.  Run: streamlit run app/app.py"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from PIL import Image, ImageOps
from tensorflow import keras

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import CLASSES, MODELS_DIR
from src.decision import decide
from src.gradcam import gradcam, overlay

st.set_page_config(page_title="Olive leaf check", page_icon="🫒")


@st.cache_resource
def load():
    info = json.loads((MODELS_DIR / "final_model.json").read_text())
    return keras.models.load_model(MODELS_DIR / info["model_file"]), info


model, info = load()

st.title("🫒 Olive leaf check")
st.write("Put **one leaf on a white sheet of paper**, take a photo and upload it.")
file = st.file_uploader("Photo of the leaf", type=["jpg", "jpeg", "png"])

if file:
    photo = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
    if photo.height > photo.width:                 # the training photos are all horizontal
        photo = photo.rotate(90, expand=True)
    image = cv2.resize(np.array(photo), (info["size"], info["size"]), interpolation=cv2.INTER_AREA)
    p = model.predict(image[None], verbose=0)[0]
    k, advice = decide(p, info["threshold"])

    if k is None:
        st.warning(f"**Not sure** (highest score: {p.max():.0%}). {advice}")
    elif k == 0:
        st.success(f"**{CLASSES[k]}** ({p[k]:.0%}). {advice}")
    else:
        st.error(f"**{CLASSES[k]}** ({p[k]:.0%}). {advice}")

    left, right = st.columns(2)
    show = np.array(photo.resize((480, 360)))
    cam = cv2.resize(gradcam(model, image), (480, 360))
    left.image(show, caption="Your photo")
    right.image(overlay(show, cam), caption="Red = where the model looked")

    st.subheader("Score of each class")
    for name, value in zip(CLASSES, p):
        st.progress(float(value), text=f"{name}: {value:.1%}")

st.caption("Student project. The model knows only 2 diseases and was trained on leaves from Turkey. "
           "It helps to decide, it does not replace an agricultural expert.")
