import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps
from tensorflow.keras.models import load_model as keras_load_model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from ultralytics import YOLO


# =========================================================
# PAGE CONFIGURATION
# =========================================================
st.set_page_config(
    page_title="Aerial Vision | Bird & Drone Intelligence",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
CLASSIFIER_PATH = BASE_DIR / "Best_Bird_Drone_Classifier.keras"
DETECTOR_PATH = BASE_DIR / "yolo26n.pt"
CLASS_NAMES_PATH = BASE_DIR / "class_names.json"

# Reported project metrics from the project README/model report.
CLASSIFIER_ACCURACY = 97.67
DETECTOR_MAP50 = 83.91


# =========================================================
# PROFESSIONAL UI STYLING
# =========================================================
st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(180deg, #f5f8fc 0%, #eef3f9 100%);
    }
    [data-testid="stHeader"] {
        background: rgba(245, 248, 252, 0.85);
    }
    .hero {
        padding: 1.45rem 1.6rem;
        border-radius: 18px;
        background: linear-gradient(120deg, #10243a 0%, #174c68 55%, #167d83 100%);
        color: white;
        margin-bottom: 1.2rem;
        box-shadow: 0 8px 24px rgba(16, 36, 58, 0.14);
    }
    .hero h1 {
        color: white;
        font-size: 2rem;
        margin: 0 0 .35rem 0;
    }
    .hero p {
        color: #e4f1f6;
        margin: 0;
        font-size: 1rem;
    }
    .section-note {
        color: #536579;
        font-size: .94rem;
        margin-top: -.35rem;
    }
    .metric-card {
        background: white;
        border: 1px solid #e4ebf2;
        border-radius: 14px;
        padding: 1rem 1.1rem;
        min-height: 105px;
        box-shadow: 0 3px 12px rgba(30, 55, 80, .04);
    }
    .metric-label {
        color: #607286;
        font-size: .82rem;
        margin-bottom: .3rem;
    }
    .metric-value {
        color: #142b40;
        font-size: 1.65rem;
        font-weight: 700;
    }
    .stButton > button[kind="primary"] {
        border-radius: 10px;
        font-weight: 650;
        min-height: 2.8rem;
    }
    div[data-testid="stFileUploader"] {
        background: white;
        border-radius: 12px;
        padding: .4rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# MODEL LOADING
# =========================================================
@st.cache_resource(show_spinner="Loading MobileNetV2 classifier...")
def load_classifier():
    if not CLASSIFIER_PATH.exists():
        raise FileNotFoundError(
            f"Missing classifier file: {CLASSIFIER_PATH.name}"
        )
    return keras_load_model(CLASSIFIER_PATH, compile=False)


@st.cache_resource(show_spinner="Loading YOLO26 detector...")
def load_detector():
    if not DETECTOR_PATH.exists():
        raise FileNotFoundError(
            f"Missing detector file: {DETECTOR_PATH.name}"
        )
    return YOLO(str(DETECTOR_PATH))


@st.cache_data
def load_class_names():
    if CLASS_NAMES_PATH.exists():
        with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as file:
            names = json.load(file)
        if isinstance(names, list) and names:
            return [str(name) for name in names]
    return ["bird", "drone"]


CLASS_NAMES = load_class_names()


def get_classifier_input_size(model):
    """Read the classifier input dimensions, with 224x224 as fallback."""
    shape = model.input_shape
    if isinstance(shape, list):
        shape = shape[0]

    height = shape[1] if len(shape) > 2 and shape[1] else 224
    width = shape[2] if len(shape) > 2 and shape[2] else 224
    return int(height), int(width)


def classifier_predict(image, model):
    """
    Predict one image using MobileNetV2 preprocessing.
    class_names.json order is used for multi-class output.
    For a single sigmoid output, index 1 is treated as the positive class.
    """
    height, width = get_classifier_input_size(model)
    resized = image.resize((width, height))
    array = np.asarray(resized, dtype=np.float32)
    array = np.expand_dims(array, axis=0)
    array = preprocess_input(array)

    raw = np.asarray(model.predict(array, verbose=0)).reshape(-1)

    if raw.size == 1:
        positive_probability = float(np.clip(raw[0], 0.0, 1.0))
        probabilities = np.array(
            [1.0 - positive_probability, positive_probability],
            dtype=float,
        )
        names = CLASS_NAMES[:2] if len(CLASS_NAMES) >= 2 else ["bird", "drone"]
    else:
        values = raw.astype(float)
        if (
            np.all(values >= 0)
            and np.all(values <= 1)
            and np.isclose(np.sum(values), 1.0, atol=0.03)
        ):
            probabilities = values
        else:
            shifted = values - np.max(values)
            exp_values = np.exp(shifted)
            probabilities = exp_values / np.sum(exp_values)

        names = CLASS_NAMES
        if len(names) != len(probabilities):
            names = [f"Class {i}" for i in range(len(probabilities))]

    best_index = int(np.argmax(probabilities))
    return names[best_index], float(probabilities[best_index]), {
        str(names[i]): float(probabilities[i])
        for i in range(len(probabilities))
    }


def detector_predict(image, model, confidence, image_size):
    """Run YOLO and return the annotated image plus structured detections."""
    image_array = np.asarray(image.convert("RGB"))
    results = model.predict(
        source=image_array,
        conf=confidence,
        imgsz=image_size,
        verbose=False,
    )
    result = results[0]

    # Ultralytics plot() returns BGR; channel reversal converts it to RGB.
    plotted = result.plot()
    annotated = Image.fromarray(plotted[:, :, ::-1].copy())

    rows = []
    if result.boxes is not None:
        names = model.names
        for box in result.boxes:
            class_id = int(box.cls[0].item())
            score = float(box.conf[0].item())
            if isinstance(names, dict):
                label = names.get(class_id, str(class_id))
            else:
                label = names[class_id]

            x1, y1, x2, y2 = [
                int(value) for value in box.xyxy[0].tolist()
            ]
            rows.append(
                {
                    "Class": str(label),
                    "Confidence (%)": round(score * 100, 2),
                    "X1": x1,
                    "Y1": y1,
                    "X2": x2,
                    "Y2": y2,
                }
            )

    return annotated, rows


def open_uploaded_image(uploaded_file):
    """Safely open and orient an uploaded image."""
    image = Image.open(uploaded_file)
    image = ImageOps.exif_transpose(image).convert("RGB")
    return image


def metric_card(label, value):
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# =========================================================
# SIDEBAR
# =========================================================
with st.sidebar:
    st.markdown("## 🛰️ Aerial Vision")
    st.caption("Bird & Drone Intelligence Platform")
    st.divider()

    selected_page = st.radio(
        "NAVIGATION",
        [
            "Dashboard",
            "Image Classification",
            "Object Detection",
            "Batch Analysis",
            "Model Insights",
        ],
        label_visibility="visible",
    )

    st.divider()
    st.markdown("### Detection controls")
    confidence_threshold = st.slider(
        "Confidence threshold",
        min_value=0.05,
        max_value=0.95,
        value=0.25,
        step=0.05,
        help="Higher values show only more confident detections.",
    )
    image_size = st.select_slider(
        "YOLO image size",
        options=[320, 416, 512, 640, 800, 1024],
        value=640,
    )
    st.caption("These controls apply to YOLO object detection.")

    st.divider()
    st.caption("Models: MobileNetV2 + YOLO26n")
    st.caption("Project: Aerial Object Classification & Detection")


# =========================================================
# HEADER
# =========================================================
st.markdown(
    """
    <div class="hero">
        <h1>🛰️ Aerial Object Classification & Detection</h1>
        <p>Intelligent image analysis to distinguish birds from drones,
        detect objects, and review model predictions.</p>
    </div>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# DASHBOARD
# =========================================================
if selected_page == "Dashboard":
    st.subheader("Project Dashboard")
    st.markdown(
        '<p class="section-note">A quick overview of the two deep-learning models and available tools.</p>',
        unsafe_allow_html=True,
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        metric_card("Classification model", "MobileNetV2")
    with c2:
        metric_card("Classification test accuracy", f"{CLASSIFIER_ACCURACY:.2f}%")
    with c3:
        metric_card("YOLO26n mAP@50", f"{DETECTOR_MAP50:.2f}%")

    st.markdown("### What can you do here?")
    left, right = st.columns(2)

    with left:
        st.markdown("#### 🧠 Image Classification")
        st.write(
            "Upload one image and let MobileNetV2 classify the complete "
            "image as Bird or Drone. View the predicted class and confidence."
        )
        st.markdown("#### 📁 Batch Analysis")
        st.write(
            "Upload multiple images and generate a table of classification "
            "or detection results for the whole batch."
        )

    with right:
        st.markdown("#### 🎯 Object Detection")
        st.write(
            "Use YOLO26n to locate objects in an image, draw bounding boxes, "
            "and inspect each detected class and confidence score."
        )
        st.markdown("#### 📊 Model Insights")
        st.write(
            "Review the reported evaluation metrics and understand the "
            "difference between classification accuracy and detection mAP."
        )

    st.info(
        "Tip: Use Image Classification when you want one overall label for "
        "the image. Use Object Detection when you want to locate one or more "
        "birds or drones inside the image."
    )

    st.markdown("### Supported classes")
    st.write("The classification labels stored in `class_names.json` are:")
    st.write(", ".join(name.title() for name in CLASS_NAMES))


# =========================================================
# IMAGE CLASSIFICATION
# =========================================================
elif selected_page == "Image Classification":
    st.subheader("🧠 Image Classification")
    st.markdown(
        '<p class="section-note">MobileNetV2 predicts whether the uploaded image represents a Bird or a Drone.</p>',
        unsafe_allow_html=True,
    )

    try:
        classifier = load_classifier()
    except Exception as error:
        st.error(f"Could not load the MobileNetV2 model: {error}")
        st.stop()

    uploaded = st.file_uploader(
        "Upload one image for classification",
        type=["jpg", "jpeg", "png", "webp"],
        key="single_classifier_upload",
    )

    if uploaded:
        try:
            image = open_uploaded_image(uploaded)
            st.image(image, caption=uploaded.name, use_container_width=True)

            if st.button("Classify Image", type="primary", use_container_width=True):
                with st.spinner("Classifying image..."):
                    label, confidence, scores = classifier_predict(
                        image, classifier
                    )

                result_col, confidence_col = st.columns(2)
                with result_col:
                    metric_card("Predicted class", label.title())
                with confidence_col:
                    metric_card("Prediction confidence", f"{confidence * 100:.2f}%")

                st.markdown("### Class probabilities")
                probability_df = pd.DataFrame(
                    [
                        {
                            "Class": name.title(),
                            "Probability (%)": round(score * 100, 2),
                        }
                        for name, score in scores.items()
                    ]
                ).sort_values("Probability (%)", ascending=False)

                st.bar_chart(
                    probability_df.set_index("Class"),
                    y="Probability (%)",
                    use_container_width=True,
                )
                st.dataframe(
                    probability_df,
                    hide_index=True,
                    use_container_width=True,
                )

        except Exception as error:
            st.error(f"Could not process this image: {error}")


# =========================================================
# OBJECT DETECTION
# =========================================================
elif selected_page == "Object Detection":
    st.subheader("🎯 YOLO26 Object Detection")
    st.markdown(
        '<p class="section-note">Find and locate birds or drones with bounding boxes and per-object confidence scores.</p>',
        unsafe_allow_html=True,
    )

    try:
        detector = load_detector()
    except Exception as error:
        st.error(f"Could not load the YOLO26 model: {error}")
        st.stop()

    uploaded = st.file_uploader(
        "Upload one image for object detection",
        type=["jpg", "jpeg", "png", "webp"],
        key="single_detector_upload",
    )

    if uploaded:
        try:
            image = open_uploaded_image(uploaded)
            original_col, result_col = st.columns(2)

            with original_col:
                st.markdown("#### Original image")
                st.image(image, use_container_width=True)

            if st.button("Run Object Detection", type="primary", use_container_width=True):
                with st.spinner("YOLO26 is analyzing the image..."):
                    annotated, detections = detector_predict(
                        image,
                        detector,
                        confidence_threshold,
                        image_size,
                    )

                with result_col:
                    st.markdown("#### Detection output")
                    st.image(annotated, use_container_width=True)

                st.markdown("### Detection summary")
                if detections:
                    detection_df = pd.DataFrame(detections)
                    total = len(detections)
                    highest = detection_df["Confidence (%)"].max()
                    mean_conf = detection_df["Confidence (%)"].mean()

                    a, b, c = st.columns(3)
                    with a:
                        metric_card("Objects detected", str(total))
                    with b:
                        metric_card("Highest confidence", f"{highest:.2f}%")
                    with c:
                        metric_card("Average confidence", f"{mean_conf:.2f}%")

                    st.markdown("#### Detected objects")
                    st.dataframe(
                        detection_df,
                        hide_index=True,
                        use_container_width=True,
                    )

                    class_counts = (
                        detection_df.groupby("Class")
                        .size()
                        .reset_index(name="Count")
                    )
                    st.markdown("#### Class-wise object count")
                    st.bar_chart(
                        class_counts.set_index("Class"),
                        y="Count",
                        use_container_width=True,
                    )

                    st.download_button(
                        "Download detection report (CSV)",
                        detection_df.to_csv(index=False).encode("utf-8"),
                        file_name="yolo26_detection_report.csv",
                        mime="text/csv",
                    )
                else:
                    st.warning(
                        "No objects were detected at the selected confidence "
                        "threshold. Try lowering the threshold or uploading "
                        "another image."
                    )

        except Exception as error:
            st.error(f"Detection failed: {error}")


# =========================================================
# BATCH ANALYSIS
# =========================================================
elif selected_page == "Batch Analysis":
    st.subheader("📁 Batch Image Analysis")
    st.markdown(
        '<p class="section-note">Upload several images at once and run either classification or object detection.</p>',
        unsafe_allow_html=True,
    )

    batch_mode = st.radio(
        "Choose analysis type",
        ["Classification (MobileNetV2)", "Object Detection (YOLO26n)"],
        horizontal=True,
    )

    files = st.file_uploader(
        "Select multiple images",
        type=["jpg", "jpeg", "png", "webp"],
        accept_multiple_files=True,
        key="batch_image_upload",
    )

    if files:
        st.caption(f"{len(files)} image(s) selected.")
        preview_cols = st.columns(min(4, len(files)))
        for index, file in enumerate(files[:4]):
            try:
                preview = open_uploaded_image(file)
                with preview_cols[index]:
                    st.image(preview, caption=file.name, use_container_width=True)
            except Exception:
                with preview_cols[index]:
                    st.warning(f"Cannot preview {file.name}")

        if len(files) > 4:
            st.caption(f"Showing 4 previews out of {len(files)} selected images.")

        if st.button("Process Batch", type="primary", use_container_width=True):
            output_rows = []

            try:
                if batch_mode.startswith("Classification"):
                    classifier = load_classifier()
                    progress = st.progress(0, text="Starting classification...")

                    for index, file in enumerate(files):
                        image = open_uploaded_image(file)
                        label, score, _ = classifier_predict(image, classifier)
                        output_rows.append(
                            {
                                "File": file.name,
                                "Predicted Class": label.title(),
                                "Confidence (%)": round(score * 100, 2),
                                "Status": "Success",
                            }
                        )
                        progress.progress(
                            (index + 1) / len(files),
                            text=f"Classifying {index + 1} of {len(files)}",
                        )

                else:
                    detector = load_detector()
                    progress = st.progress(0, text="Starting detection...")

                    for index, file in enumerate(files):
                        image = open_uploaded_image(file)
                        _, detections = detector_predict(
                            image,
                            detector,
                            confidence_threshold,
                            image_size,
                        )

                        if detections:
                            class_counts = {}
                            for detection in detections:
                                class_name = detection["Class"]
                                class_counts[class_name] = (
                                    class_counts.get(class_name, 0) + 1
                                )

                            output_rows.append(
                                {
                                    "File": file.name,
                                    "Objects Detected": len(detections),
                                    "Detected Classes": ", ".join(
                                        f"{key}: {value}"
                                        for key, value in class_counts.items()
                                    ),
                                    "Highest Confidence (%)": max(
                                        item["Confidence (%)"]
                                        for item in detections
                                    ),
                                    "Status": "Success",
                                }
                            )
                        else:
                            output_rows.append(
                                {
                                    "File": file.name,
                                    "Objects Detected": 0,
                                    "Detected Classes": "None",
                                    "Highest Confidence (%)": 0.0,
                                    "Status": "No objects detected",
                                }
                            )

                        progress.progress(
                            (index + 1) / len(files),
                            text=f"Detecting {index + 1} of {len(files)}",
                        )

                results_df = pd.DataFrame(output_rows)
                st.session_state["batch_results"] = results_df
                st.success("Batch processing completed.")

            except Exception as error:
                st.error(f"Batch processing stopped: {error}")

    if "batch_results" in st.session_state:
        st.markdown("### Batch results")
        results_df = st.session_state["batch_results"]
        st.dataframe(
            results_df,
            use_container_width=True,
            hide_index=True,
        )

        st.download_button(
            "Download batch results (CSV)",
            results_df.to_csv(index=False).encode("utf-8"),
            file_name="bird_drone_batch_results.csv",
            mime="text/csv",
        )


# =========================================================
# MODEL INSIGHTS
# =========================================================
elif selected_page == "Model Insights":
    st.subheader("📊 Model Insights & Project Information")
    st.markdown(
        '<p class="section-note">Reported evaluation results from the project repository.</p>',
        unsafe_allow_html=True,
    )

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("### MobileNetV2")
        metric_card("Test classification accuracy", f"{CLASSIFIER_ACCURACY:.2f}%")
        st.write(
            "Task: Image classification. It assigns one overall class to "
            "the uploaded image using the trained Keras model."
        )

    with col2:
        st.markdown("### YOLO26n")
        metric_card("Reported mAP@50", f"{DETECTOR_MAP50:.2f}%")
        st.write(
            "Task: Object detection. It identifies object locations and "
            "returns bounding boxes, class labels, and confidence scores."
        )

    st.markdown("### Understanding the metrics")
    st.warning(
        "Classification accuracy and object-detection mAP@50 measure "
        "different tasks. They should not be compared as if they were "
        "the same metric."
    )

    st.markdown("### Project technology")
    st.write(
        "Python · Streamlit · TensorFlow/Keras · MobileNetV2 · "
        "Ultralytics YOLO26n · NumPy · Pandas · Pillow"
    )

    st.markdown("### Model files")
    files_status = pd.DataFrame(
        [
            {
                "File": CLASSIFIER_PATH.name,
                "Purpose": "MobileNetV2 image classifier",
                "Available": CLASSIFIER_PATH.exists(),
            },
            {
                "File": DETECTOR_PATH.name,
                "Purpose": "YOLO26n object detector",
                "Available": DETECTOR_PATH.exists(),
            },
            {
                "File": CLASS_NAMES_PATH.name,
                "Purpose": "Classification label order",
                "Available": CLASS_NAMES_PATH.exists(),
            },
        ]
    )
    st.dataframe(files_status, hide_index=True, use_container_width=True)

    st.caption(
        "Reported metrics are taken from the project README/model report. "
        "Live predictions depend on the uploaded image and selected model."
    )


# =========================================================
# FOOTER
# =========================================================
st.divider()
st.markdown(
    """
    <div style="text-align:center; color:#6b7d90; padding:.4rem 0 1rem 0;">
        <b>Aerial Object Classification & Detection</b><br>
        Bird vs Drone Intelligence · MobileNetV2 + YOLO26n
    </div>
    """,
    unsafe_allow_html=True,
)
