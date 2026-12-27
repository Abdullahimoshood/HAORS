
import streamlit as st
import pandas as pd
import threading
import av

from pathlib import Path
from collections import Counter
from PIL import Image
from ultralytics import YOLO
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase

st.set_page_config(
    page_title="HAORS | AI Recognition",
    page_icon="🔍",
    layout="wide"
)

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "haors_v2_best.pt"

HAORS_GROUPS = {
    "Human": ["Person"],
    "Animal": ["Dog", "Cat", "Bird", "Horse", "Cattle", "Elephant"],
    "Object": ["Car", "Bicycle", "Couch"]
}

MODEL_LOCK = threading.Lock()

@st.cache_resource
def load_model():
    return YOLO(str(MODEL_PATH))

model = load_model()

class HAORSVideoProcessor(VideoProcessorBase):

    def __init__(self, confidence=0.25):
        self.confidence = confidence

    def recv(self, frame):
        image = frame.to_ndarray(format="bgr24")

        with MODEL_LOCK:
            result = model.predict(
                source=image,
                imgsz=320,
                conf=self.confidence,
                verbose=False
            )[0]

        annotated = result.plot()

        return av.VideoFrame.from_ndarray(
            annotated,
            format="bgr24"
        )

st.title("HAORS")
st.subheader("Human, Animal and Object Recognition System")

st.write(
    "An AI-powered computer vision system for detecting "
    "people, animals and everyday objects."
)

st.divider()

confidence = st.slider(
    "Detection confidence threshold",
    min_value=0.10,
    max_value=0.90,
    value=0.25,
    step=0.05
)

camera_tab, upload_tab = st.tabs([
    "Live Camera Detection",
    "Image Upload Detection"
])

with camera_tab:
    st.subheader("Real-Time Camera Recognition")

    st.info(
        "Allow camera access when your browser requests permission. "
        "Click START to begin live detection."
    )

    webrtc_ctx = webrtc_streamer(
        key="haors-live-camera",
        video_processor_factory=lambda: HAORSVideoProcessor(confidence),
        rtc_configuration={
            "iceServers": [
                {"urls": ["stun:stun.l.google.com:19302"]}
            ]
        },
        media_stream_constraints={
            "video": True,
            "audio": False
        },
        async_processing=True
    )

    if webrtc_ctx.state.playing:
        st.success("HAORS live detection is running.")

    st.caption(
        "For best performance, use a stable internet connection "
        "and allow access to your webcam."
    )

with upload_tab:
    st.subheader("Upload an Image")

    uploaded_file = st.file_uploader(
        "Choose an image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")

        with st.spinner("HAORS is analysing your image..."):
            with MODEL_LOCK:
                result = model.predict(
                    source=image,
                    imgsz=320,
                    conf=confidence,
                    verbose=False
                )[0]

        detections = []

        if result.boxes is not None:
            for box in result.boxes:
                class_id = int(box.cls[0])
                class_name = model.names[class_id]
                score = float(box.conf[0])

                group = next(
                    (name for name, classes in HAORS_GROUPS.items()
                     if class_name in classes),
                    "Other"
                )

                detections.append({
                    "Class": class_name,
                    "Group": group,
                    "Confidence": round(score * 100, 2)
                })

        annotated_image = result.plot()[:, :, ::-1]

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Original Image")
            st.image(image, use_container_width=True)

        with col2:
            st.subheader("HAORS Detection")
            st.image(annotated_image, use_container_width=True)

        st.divider()
        st.subheader("Detection Summary")

        group_counts = Counter(item["Group"] for item in detections)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Detections", len(detections))
        c2.metric("Humans", group_counts["Human"])
        c3.metric("Animals", group_counts["Animal"])
        c4.metric("Objects", group_counts["Object"])

        if detections:
            st.subheader("Individual Class Counts")

            class_counts = Counter(item["Class"] for item in detections)

            st.dataframe(
                pd.DataFrame([
                    {"Class": name, "Count": count}
                    for name, count in class_counts.items()
                ]),
                use_container_width=True,
                hide_index=True
            )

            st.subheader("Detection Details")

            st.dataframe(
                pd.DataFrame(detections),
                use_container_width=True,
                hide_index=True
            )
        else:
            st.warning(
                "No objects detected. Try lowering the confidence threshold."
            )
    else:
        st.info("Upload an image to begin recognition.")

st.divider()
st.caption("HAORS V2 | AI Computer Vision Project")
