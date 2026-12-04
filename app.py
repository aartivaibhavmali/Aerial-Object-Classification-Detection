
from pathlib import Path

import streamlit as st
import numpy as np
from PIL import Image
from ultralytics import YOLO


# --------------------------------------------------
# Page configuration
# --------------------------------------------------
st.set_page_config(
    page_title="Bird vs Drone Detection",
    page_icon="🦅",
    layout="wide"
)

st.title("🦅 Bird vs Drone Detection")
st.write(
    "Upload an image to detect whether it contains a Bird or a Drone."
)

# --------------------------------------------------
# Model configuration
# --------------------------------------------------
MODEL_PATH = Path(__file__).parent / "yolo26n.pt"


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH.name}. "
            "Upload yolo26n.pt to your GitHub repository root."
        )

    return YOLO(str(MODEL_PATH))


# --------------------------------------------------
# Load model
# --------------------------------------------------
try:
    model = load_model()
    st.success("YOLO26 model loaded successfully.")
except Exception as error:
    st.error(f"Could not load the YOLO model: {error}")
    st.stop()


# --------------------------------------------------
# User controls
# --------------------------------------------------
confidence = st.slider(
    "Confidence Threshold",
    min_value=0.10,
    max_value=1.00,
    value=0.25,
    step=0.05
)

image_size = st.select_slider(
    "Image Size",
    options=[320, 416, 512, 640, 768, 1024],
    value=640
)

uploaded_file = st.file_uploader(
    "Upload an image",
    type=["jpg", "jpeg", "png"]
)


# --------------------------------------------------
# Prediction
# --------------------------------------------------
if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")
    image_array = np.array(image)

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Original Image")
        st.image(image, use_container_width=True)

    if st.button("Detect Objects", type="primary"):

        with st.spinner("Detecting objects..."):

            try:
                results = model.predict(
                    source=image_array,
                    conf=confidence,
                    imgsz=image_size,
                    verbose=False
                )

                result = results[0]

                # YOLO plot returns a BGR image.
                # Reverse the channels to display it correctly with PIL.
                annotated_array = result.plot()
                annotated_image = Image.fromarray(
                    annotated_array[:, :, ::-1]
                )

                with col2:
                    st.subheader("Detection Results")
                    st.image(
                        annotated_image,
                        use_container_width=True
                    )

                st.subheader("Prediction Details")

                if result.boxes is not None and len(result.boxes) > 0:

                    detections = []

                    for box in result.boxes:
                        class_id = int(box.cls[0].item())
                        score = float(box.conf[0].item())

                        class_name = model.names[class_id]

                        detections.append({
                            "Detected Class": str(class_name),
                            "Confidence": f"{score * 100:.2f}%"
                        })

                    st.dataframe(
                        detections,
                        use_container_width=True,
                        hide_index=True
                    )

                    detected_classes = sorted({
                        item["Detected Class"]
                        for item in detections
                    })

                    st.success(
                        "Detected: " + ", ".join(detected_classes)
                    )

                    st.metric(
                        "Total Objects Detected",
                        len(detections)
                    )

                    average_confidence = (
                        sum(
                            float(item["Confidence"].replace("%", ""))
                            for item in detections
                        ) / len(detections)
                    )

                    st.metric(
                        "Average Confidence",
                        f"{average_confidence:.2f}%"
                    )

                else:
                    st.warning(
                        "No Bird or Drone detected. "
                        "Try another image or lower the confidence threshold."
                    )

            except Exception as error:
                st.error(f"Prediction failed: {error}")

else:
    st.info("Please upload an image to begin detection.")

st.divider()
st.caption("Bird vs Drone Detection | Powered by Ultralytics YOLO26")
