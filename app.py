import streamlit as st
import cv2
import numpy as np
from PIL import Image
from pathlib import Path

# Diagnose OpenCV and Ultralytics imports
import traceback

st.set_page_config(
    page_title="Bird vs Drone Detection",
    page_icon="🦅"
)

# Diagnose OpenCV
try:
    import cv2

    st.success(
        f"OpenCV loaded successfully: {cv2.__version__}"
    )

except Exception:
    st.error("OpenCV loading failed")
    st.code(traceback.format_exc())
    st.stop()

# Diagnose Ultralytics
try:
    from ultralytics import YOLO

    st.success("Ultralytics YOLO imported successfully!")

except Exception:
    st.error("Ultralytics loading failed")
    st.code(traceback.format_exc())
    st.stop()


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Bird vs Drone Detection",
    page_icon="🦅",
    layout="wide"
)

st.title("🦅 Bird vs Drone Detection System")

st.markdown(
    """
    Upload an image to detect **Birds and Drones**
    using a trained YOLO26 object detection model.
    """
)

st.divider()

# ==========================================
# 2. MODEL CONFIGURATION
# ==========================================

MODEL_PATH = Path(__file__).parent / "best.pt"


@st.cache_resource
def load_model(model_path):
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file not found: {model_path}"
        )

    return YOLO(str(model_path))


# Load model
try:
    model = load_model(MODEL_PATH)
    st.success("YOLO26 model loaded successfully!")

except Exception as e:
    st.error("Unable to load the YOLO model.")
    st.exception(e)
    st.stop()


# ==========================================
# 3. SIDEBAR SETTINGS
# ==========================================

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
    "Increase the confidence threshold to filter "
    "out less-confident detections."
)


# ==========================================
# 4. IMAGE UPLOAD
# ==========================================

uploaded_file = st.file_uploader(
    "📤 Upload a Bird or Drone Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is None:

    st.info(
        "Please upload a JPG, JPEG, or PNG image "
        "to start detection."
    )

else:

    try:
        image = Image.open(uploaded_file).convert("RGB")

    except (UnidentifiedImageError, OSError):
        st.error("Invalid image. Please upload a valid image.")
        st.stop()

    image_array = np.array(image)

    # Display original image
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("📷 Original Image")

        st.image(
            image,
            caption="Uploaded Image",
            use_container_width=True
        )

    # ==========================================
    # 5. RUN YOLO26 DETECTION
    # ==========================================

    if st.button(
        "🔍 Detect Bird / Drone",
        type="primary",
        use_container_width=True
    ):

        try:
            with st.spinner("Analyzing image... Please wait."):

                results = model.predict(
                    source=image_array,
                    conf=confidence_threshold,
                    imgsz=image_size,
                    verbose=False
                )

                result = results[0]

                detections = []

                if result.boxes is not None:

                    for box in result.boxes:

                        class_id = int(box.cls[0].item())

                        confidence = float(
                            box.conf[0].item()
                        )

                        class_name = model.names[class_id]

                        x1, y1, x2, y2 = (
                            box.xyxy[0]
                            .cpu()
                            .numpy()
                            .astype(int)
                        )

                        detections.append({
                            "Class": str(class_name),
                            "Confidence": round(
                                confidence * 100, 2
                            ),
                            "X1": int(x1),
                            "Y1": int(y1),
                            "X2": int(x2),
                            "Y2": int(y2)
                        })

            # ==========================================
            # 6. DISPLAY DETECTION RESULTS
            # ==========================================

            with col2:

                st.subheader("🎯 Detection Result")

                if detections:

                    best_detection = max(
                        detections,
                        key=lambda x: x["Confidence"]
                    )

                    st.success(
                        f"Prediction: {best_detection['Class']}"
                    )

                    st.metric(
                        "Highest Confidence Score",
                        f"{best_detection['Confidence']:.2f}%"
                    )

                    # Plot bounding boxes
                    annotated_image = result.plot()

                    # Convert BGR to RGB without direct cv2 import
                    annotated_image = annotated_image[:, :, ::-1].copy()

                    st.image(
                        annotated_image,
                        caption="YOLO26 Detection with Bounding Boxes",
                        use_container_width=True
                    )

                else:

                    st.warning(
                        "No Bird or Drone detected. "
                        "Try another image or lower the confidence threshold."
                    )

            # ==========================================
            # 7. DISPLAY ALL DETECTION DETAILS
            # ==========================================

            if detections:

                st.divider()

                st.subheader("📊 Detection Details")

                detection_df = pd.DataFrame(detections)

                st.dataframe(
                    detection_df,
                    use_container_width=True,
                    hide_index=True
                )

                st.info(
                    f"Total Objects Detected: {len(detections)}"
                )

                # Class-wise summary
                st.subheader("Class-wise Summary")

                summary = (
                    detection_df
                    .groupby("Class")
                    .size()
                    .reset_index(name="Number of Objects")
                )

                st.dataframe(
                    summary,
                    use_container_width=True,
                    hide_index=True
                )

        except Exception as e:

            st.error("An error occurred during prediction.")
            st.exception(e)


# ==========================================
# 8. FOOTER
# ==========================================

st.divider()

st.caption(
    "Bird vs Drone Detection System | "
    "Powered by Streamlit, Python and YOLO26"
)
