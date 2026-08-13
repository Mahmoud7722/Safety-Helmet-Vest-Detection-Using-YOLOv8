"""
PPE Detection App - Helmet & Vest Detector
Deployment layer for the YOLOv8 model trained in helmet-vest.ipynb
"""

import streamlit as st
from ultralytics import YOLO
from PIL import Image
import numpy as np
import tempfile
import cv2
from collections import Counter

# ---------- Page Setup ----------
st.set_page_config(
    page_title="PPE Detection System",
    page_icon="🦺",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------- Custom UI Styling ----------
st.markdown("""
    <style>
    .main-header {
        background: linear-gradient(135deg, #1e293b, #0f172a);
        padding: 20px 25px;
        border-radius: 12px;
        border: 1px solid #334155;
        margin-bottom: 25px;
    }
    .main-header h1 {
        color: #f8fafc;
        margin: 0;
        font-size: 2.2rem;
        font-weight: 700;
    }
    .main-header p {
        color: #94a3b8;
        margin-top: 6px;
        margin-bottom: 0;
        font-size: 1rem;
    }
    </style>
""", unsafe_allow_html=True)

# ---------- Header Section ----------
st.markdown("""
    <div class="main-header">
        <h1>🦺 PPE Detection System</h1>
        <p>Real-time Helmet & Safety Vest detection powered by fine-tuned YOLOv8</p>
    </div>
""", unsafe_allow_html=True)

# ---------- Load Model (Cached) ----------
@st.cache_resource
def load_model():
    return YOLO("best.pt")

model = load_model()

# ---------- Sidebar Configurations ----------
st.sidebar.header("⚙️ Configuration")
st.sidebar.divider()

conf_threshold = st.sidebar.slider(
    "Confidence Threshold", 
    min_value=0.10, 
    max_value=1.00, 
    value=0.50, 
    step=0.05
)

mode = st.sidebar.radio("Select Input Mode", ["Image", "Video"])

st.sidebar.divider()
st.sidebar.caption("🤖 **Model:** YOLOv8n fine-tuned")
st.sidebar.caption("🏷️ **Classes:** Helmet, Vest")

# ---------- Image Mode ----------
if mode == "Image":
    col1, col2 = st.columns([1, 1], gap="large")

    with col1:
        st.subheader("📥 Input Source")
        uploaded_file = st.file_uploader(
            "Upload an image for analysis", 
            type=["jpg", "jpeg", "png"]
        )

        if uploaded_file is not None:
            image = Image.open(uploaded_file).convert("RGB")
            st.image(image, caption="Original Image", use_container_width=True)

    with col2:
        st.subheader("📊 Detection & Analytics")

        if uploaded_file is not None:
            with st.spinner("Analyzing image..."):
                results = model.predict(source=np.array(image), conf=conf_threshold)
                result = results[0]
                annotated = result.plot()  # BGR numpy array
                annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)

            boxes = result.boxes
            if len(boxes) > 0:
                # Count detected objects
                class_ids = [int(c) for c in boxes.cls]
                class_names = [model.names[i].lower() for i in class_ids]
                counts = Counter(class_names)

                # Metrics Dashboard
                m1, m2, m3 = st.columns(3)
                m1.metric("Total Objects", len(boxes))
                m2.metric("Helmets 🪖", counts.get("helmet", 0))
                m3.metric("Vests 🦺", counts.get("vest", 0))

                st.divider()
                st.image(annotated_rgb, caption="Processed Result", use_container_width=True)
                st.success(f"Successfully processed. Total objects detected: {len(boxes)}")
            else:
                st.image(annotated_rgb, caption="Processed Result", use_container_width=True)
                st.warning("No safety equipment detected with the current confidence threshold.")
        else:
            st.info("Upload an image on the left side to display detection results here.")

# ---------- Video Mode ----------
else:
    col1, col2 = st.columns([1, 1], gap="large")

    with col1:
        st.subheader("📥 Input Source")
        uploaded_video = st.file_uploader(
            "Upload a video file for analysis", 
            type=["mp4", "mov", "avi"]
        )

        if uploaded_video is not None:
            tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
            tfile.write(uploaded_video.read())
            st.video(tfile.name)

    with col2:
        st.subheader("📊 Live Video Inference")

        if uploaded_video is not None:
            if st.button("▶️ Start Video Analysis", type="primary", use_container_width=True):
                cap = cv2.VideoCapture(tfile.name)
                stframe = st.empty()
                progress_bar = st.progress(0)
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                frame_idx = 0

                while cap.isOpened():
                    ret, frame = cap.read()
                    if not ret:
                        break

                    results = model.predict(source=frame, conf=conf_threshold, verbose=False)
                    annotated = results[0].plot()
                    annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
                    stframe.image(annotated_rgb, use_container_width=True)

                    frame_idx += 1
                    if total_frames > 0:
                        progress_bar.progress(min(frame_idx / total_frames, 1.0))

                cap.release()
                st.success("Video processing complete! ✅")
        else:
            st.info("Upload a video file on the left side to start analysis.")