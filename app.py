import cv2
import numpy as np
import streamlit as st
from PIL import Image

from algorithms import canny, dog, histogram, noise

st.set_page_config(
    page_title="Edge Vision",
    page_icon="🔍",
    layout="wide"
)

MAX_SIDE = 400


def pil_to_bgr(pil_image):
    rgb = np.array(pil_image.convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def resize_if_large(img, max_side=MAX_SIDE):
    h, w = img.shape[:2]
    scale = max_side / max(h, w)
    if scale < 1:
        new_size = (int(w * scale), int(h * scale))
        return cv2.resize(img, new_size, interpolation=cv2.INTER_AREA)
    return img


@st.cache_data(show_spinner=False)
def run_canny(img, lo, hi):
    return canny.edge_detect(img, lo, hi).astype(np.uint8)


@st.cache_data(show_spinner=False)
def run_improved(img, lo, hi):
    return histogram.edge_detect(img, lo, hi).astype(np.uint8)


@st.cache_data(show_spinner=False)
def run_dog(img, sigma, zc_ratio):
    dog_raw, _, _ = dog.compute_dog(img, sigma, sigma * 1.6)
    edges = dog.zero_crossing_edges(
        dog_raw, threshold=zc_ratio * np.abs(dog_raw).max()
    )
    return edges.astype(np.uint8)


@st.cache_data(show_spinner=False)
def run_noise(img, amount, ksize):
    return noise.edge_detect(img, amount, ksize, lo, hi).astype(np.uint8)


def show_result(title, result):
    st.subheader(title)
    st.image(result, use_container_width=True, clamp=True)


with st.sidebar:
    st.subheader("📁 Upload Image")
    uploaded_file = st.file_uploader(
        "Choose an image",
        type=["jpg", "jpeg", "png"]
    )

    st.divider()

    st.subheader("⚙️ Canny")
    lo, hi = st.slider(
        "Canny thresholds (min, max)",
        min_value=0,
        max_value=255,
        value=(10, 70),
        
    )

    st.divider()

    st.subheader("⚙️ DoG Settings")
    sigma = st.slider(
        "Blur scale (sigma)",
        0.5, 4.0, 1.0, 0.1,
        
    )
    zc_ratio = st.slider(
        "Zero-crossing threshold (ratio of max)",
        0.0, 0.5, 0.05, 0.01,
       
    )

    st.divider()

    st.subheader("⚙️ Noise Settings")
    amount = st.slider(
        "Noise amount", 0.0, 0.2, 0.02, 0.01,
        
    )
    ksize = st.select_slider(
        "Median filter size", options=[3, 5, 7, 9], value=5,
        
    )

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    img = resize_if_large(pil_to_bgr(image))

    with st.sidebar:
        st.divider()
        st.subheader("🖼️ Original Image")
        st.image(image, use_container_width=True)

    canny_res = run_canny(img, lo, hi)
    dog_res = run_dog(img, sigma, zc_ratio)
    improved_res = run_improved(img, lo, hi)
    noise_res = run_noise(img, amount, ksize)

    col1, col2 = st.columns(2)
    with col1:
        show_result("Canny", canny_res)
    with col2:
        show_result("Difference of Gaussian (DoG)", dog_res)

    col3, col4 = st.columns(2)
    with col3:
        show_result("Improved Canny", improved_res)
    with col4:
        show_result("Noise Reduction", noise_res)

else:
    st.info("Upload an image to get started.")