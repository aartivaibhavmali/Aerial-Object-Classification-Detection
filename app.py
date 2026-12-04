from pathlib import Path
import streamlit as st
import numpy as np
from PIL import Image, ImageDraw
from ultralytics import YOLO


# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="Bird vs Drone Detection",
    page_icon="🦅",
    layout="wide"
)

st.title("🦅 Bird vs Drone Detection")
st.write("AI-powered object detection using YOLO26")


# ---------------- MODEL CONFIGURATION ----------------

MODEL_PATH = Path(__file__).parent / "yolo26n.pt"


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "yolo26n.pt is missing from the repository."
        )

    return YOLO(str(MODEL_PATH))


try:
    model = load_model()
    st.success("YOLO26 model loaded successfully!")

except Exception as e:
    st.error(f"Model loading failed: {e}")
    st.stop()


# ---------------- IMAGE UPLOAD ----------------

uploaded_file = st.file_uploader(
    "Upload Bird or Drone Image",
    type=["jpg", "jpeg", "png"]
)


# ---------------- SETTINGS ----------------

confidence = st.slider(
    "Confidence Threshold",
    0.10,
    1.00,
    0.25,
    0.05
)

image_size = st.select_slider(
    "Image Size",
    options=[320, 416, 512, 640, 768, 1024],
    value=640
)


# ---------------- DETECTION FUNCTION ----------------

def draw_detections(image, result, model_names):

    output_image = image.copy()
    draw = ImageDraw.Draw(output_image)

    detections = []

    if result.boxes is None:
        return output_image, detections

    for box in result.boxes:

        class_id = int(box.cls[0].item())
        score = float(box.conf[0].item())

        class_name = model_names[class_id]

        x1, y1, x2, y2 = [
            int(value) for value in box.xyxy[0].tolist()
        ]

        label = f"{class_name} {score * 100:.1f}%"

        draw.rectangle(
            [x1, y1, x2, y2],
            outline="lime",
            width=4
        )

        draw.text(
            (x1, max(0, y1 - 20)),
            label,
            fill="lime"
        )

        detections.append({
            "Detected Class": str(class_name),
            "Confidence": round(score * 100, 2)
        })

    return output_image, detections


# ---------------- PREDICTION ----------------

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.subheader("Uploaded Image")
    st.image(image, use_container_width=True)

    if st.button("Run Detection", type="primary"):

        with st.spinner("Detecting objects..."):

            try:

                image_array = np.array(image)

                results = model.predict(
                    source=image_array,
                    conf=confidence,
                    imgsz=image_size,
                    verbose=False
                )

                result = results[0]

                annotated_image, detections = draw_detections(
                    image,
                    result,
                    model.names
                )

                st.subheader("Detection Output")

                st.image(
                    annotated_image,
                    use_container_width=True
                )

                if detections:

                    st.success(
                        f"{len(detections)} object(s) detected!"
                    )

                    st.dataframe(
                        detections,
                        use_container_width=True,
                        hide_index=True
                    )

                    average_confidence = np.mean([
                        item["Confidence"]
                        for item in detections
                    ])

                    col1, col2 = st.columns(2)

                    col1.metric(
                        "Total Detections",
                        len(detections)
                    )

                    col2.metric(
                        "Average Confidence",
                        f"{average_confidence:.2f}%"
                    )

                else:

                    st.warning(
                        "No objects detected. Try another image "
                        "or lower the confidence threshold."
                    )

            except Exception as e:

                st.error(f"Detection failed: {e}")


st.divider()

st.caption(
    "Bird vs Drone Detection | Powered by YOLO26"
)
