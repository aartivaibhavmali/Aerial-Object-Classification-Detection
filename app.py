
import streamlit as st
import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO
from pathlib import Path

# -------------------------------------------------
# 1. Page Configuration
# -------------------------------------------------

st.set_page_config(
    page_title="Bird vs Drone Detection",
    page_icon="🦅",
    layout="wide"
)

st.title("🦅 Bird vs Drone Detection System")
st.markdown(
    "Upload an image to identify whether it contains "
    "a **Bird or Drone** using a trained YOLOv8 model."
)

st.divider()


# -------------------------------------------------
# 2. Load Trained YOLOv8 Model
# -------------------------------------------------

MODEL_PATH = Path(__file__).parent / "best.pt"

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    model = YOLO(str(MODEL_PATH))
    return model


try:
    model = load_model()
    st.success("YOLOv8 model loaded successfully!")

except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()


# -------------------------------------------------
# 3. Sidebar Settings
# -------------------------------------------------

st.sidebar.header("⚙️ Detection Settings")

confidence_threshold = st.sidebar.slider(
    "Confidence Threshold",
    min_value=0.10,
    max_value=1.00,
    value=0.25,
    step=0.05
)

image_size = st.sidebar.select_slider(
    "Image Size",
    options=[320, 416, 512, 640, 800, 1024],
    value=640
)

st.sidebar.info(
    "Higher confidence thresholds show only "
    "more confident detections."
)


# -------------------------------------------------
# 4. Image Upload
# -------------------------------------------------

uploaded_file = st.file_uploader(
    "📤 Upload an Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Original Image")
        st.image(
            image,
            caption="Uploaded Image",
            use_container_width=True
        )

    # -------------------------------------------------
    # 5. YOLOv8 Prediction
    # -------------------------------------------------

    if st.button("🔍 Detect Bird / Drone", type="primary"):

        with st.spinner("Analyzing image..."):

            image_array = np.array(image)

            results = model.predict(
                source=image_array,
                conf=confidence_threshold,
                imgsz=image_size,
                verbose=False
            )

            result = results[0]

            # Get class names
            class_names = model.names

            # Get detections
            detections = []

            if result.boxes is not None:

                for box in result.boxes:

                    class_id = int(box.cls[0].item())
                    confidence = float(box.conf[0].item())

                    class_name = class_names[class_id]

                    x1, y1, x2, y2 = (
                        box.xyxy[0].cpu().numpy().astype(int)
                    )

                    detections.append({
                        "class": str(class_name),
                        "confidence": confidence,
                        "box": (x1, y1, x2, y2)
                    })

            # -------------------------------------------------
            # 6. Display Prediction
            # -------------------------------------------------

            with col2:

                st.subheader("Detection Result")

                if len(detections) > 0:

                    # Highest confidence detection
                    best_detection = max(
                        detections,
                        key=lambda x: x["confidence"]
                    )

                    prediction = best_detection["class"]
                    confidence = best_detection["confidence"]

                    st.success(
                        f"Prediction: {prediction}"
                    )

                    st.metric(
                        "Confidence Score",
                        f"{confidence * 100:.2f}%"
                    )

                    # YOLO annotated image (BGR to RGB)
                    annotated_image = result.plot()

                    annotated_image = cv2.cvtColor(
                        annotated_image,
                        cv2.COLOR_BGR2RGB
                    )

                    st.image(
                        annotated_image,
                        caption="YOLOv8 Detection with Bounding Boxes",
                        use_container_width=True
                    )

                else:

                    st.warning(
                        "No Bird or Drone detected. "
                        "Try another image or adjust the confidence threshold."
                    )

            # -------------------------------------------------
            # 7. Display All Detection Details
            # -------------------------------------------------

            if len(detections) > 0:

                st.divider()
                st.subheader("📊 Detection Details")

                for i, detection in enumerate(detections, 1):

                    st.write(
                        f"**Detection {i}:** "
                        f"{detection['class']} | "
                        f"Confidence: "
                        f"{detection['confidence'] * 100:.2f}%"
                    )

                    st.caption(
                        f"Bounding Box: {detection['box']}"
                    )

                st.info(
                    f"Total Objects Detected: {len(detections)}"
                )

else:

    st.info(
        "Please upload a JPG, JPEG, or PNG image "
        "to start Bird vs Drone detection."
    )

    st.image(
        "https://placehold.co/900x350?text=Upload+Bird+or+Drone+Image",
        use_container_width=True
    )

# -------------------------------------------------
# 8. Footer
# -------------------------------------------------

st.divider()

st.caption(
    "Bird vs Drone Detection | Powered by Streamlit and YOLOv8"
)
