
import streamlit as st
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from ultralytics import YOLO
from PIL import Image
from pathlib import Path
import numpy as np
import pandas as pd
import json
import io

# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"

CLASSIFICATION_DIR = OUTPUT_DIR / "classification"
BEST_MODEL_DIR = OUTPUT_DIR / "best_models"
DETECTION_DIR = OUTPUT_DIR / "detection"

CLASSIFIER_PATH = (
    BEST_MODEL_DIR / "Best_Bird_Drone_Classifier.keras"
)

CLASS_NAMES_PATH = BEST_MODEL_DIR / "class_names.json"

YOLO_PATH = (
    DETECTION_DIR /
    "yolo26n_bird_drone" /
    "weights" /
    "best.pt"
)

COMPARISON_PATH = OUTPUT_DIR / "overall_model_comparison.csv"
YOLO_METRICS_PATH = DETECTION_DIR / "yolo26_test_metrics.json"

# ============================================================
# 2. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="AeroVision | Bird & Drone Detection",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================
# 3. PROFESSIONAL CUSTOM CSS
# ============================================================

st.markdown("""
<style>

.stApp {
    background-color: #f5f8fc;
}

[data-testid="stSidebar"] {
    background-color: #10243a;
}

[data-testid="stSidebar"] * {
    color: white !important;
}

.hero {
    background: linear-gradient(120deg, #10243a, #087e8b);
    padding: 35px;
    border-radius: 16px;
    color: white;
    margin-bottom: 25px;
}

.hero h1 {
    color: white;
    font-size: 36px;
    font-weight: 800;
}

.hero p {
    color: #e5f3f7;
    font-size: 16px;
}

.metric-card {
    background: white;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #e1e8f0;
    text-align: center;
}

.metric-value {
    font-size: 28px;
    font-weight: bold;
    color: #087e8b;
}

.metric-label {
    font-size: 14px;
    color: #64748b;
}

.section-title {
    color: #10243a;
    font-weight: 700;
}

.stButton button {
    border-radius: 9px;
    font-weight: 600;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# 4. LOAD MODEL AND METADATA
# ============================================================

@st.cache_resource
def load_classifier():
    return tf.keras.models.load_model(
        CLASSIFIER_PATH,
        compile=False
    )


@st.cache_resource
def load_detector():
    return YOLO(str(YOLO_PATH))


def load_class_names():
    if CLASS_NAMES_PATH.exists():
        with open(CLASS_NAMES_PATH, "r") as f:
            names = json.load(f)

        return [str(x).lower() for x in names]

    return ["bird", "drone"]


def load_json(path):
    if path.exists():
        with open(path, "r") as f:
            return json.load(f)

    return {}


CLASS_NAMES = load_class_names()


# ============================================================
# 5. HELPER FUNCTIONS
# ============================================================

def show_metric(label, value):

    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


def classify_image(image, model):

    image = image.convert("RGB")
    image = image.resize((224, 224))

    image_array = np.asarray(image, dtype=np.float32)

    # MobileNetV2 standard preprocessing.
    # Keep this consistent with the notebook's training pipeline.
    image_array = preprocess_input(image_array)

    image_array = np.expand_dims(image_array, axis=0)

    prediction = np.asarray(
        model.predict(image_array, verbose=0)
    )

    prediction = prediction.reshape(-1)

    # Support binary sigmoid or two-class softmax outputs.
    if len(prediction) == 1:

        drone_score = float(prediction[0])
        probabilities = np.array([
            1 - drone_score,
            drone_score
        ])

    elif len(prediction) == 2:

        probabilities = prediction.astype(float)

        if not np.allclose(probabilities.sum(), 1.0, atol=0.02):
            probabilities = tf.nn.softmax(
                probabilities
            ).numpy()

    else:
        raise ValueError(
            "Unexpected classifier output shape."
        )

    predicted_index = int(np.argmax(probabilities))

    predicted_class = CLASS_NAMES[predicted_index]

    confidence = float(probabilities[predicted_index])

    return predicted_class, confidence, probabilities


# ============================================================
# 6. SIDEBAR NAVIGATION
# ============================================================

with st.sidebar:

    st.markdown("# 🛰️ AeroVision")

    st.caption("Aerial Bird & Drone Intelligence")

    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "🏠 Dashboard",
            "🖼️ Image Classification",
            "🎯 Object Detection",
            "📊 Model Performance",
            "📘 Project Information"
        ]
    )

    st.divider()

    st.markdown("### MODEL STATUS")

    st.write(
        "🟢 Classifier Ready"
        if CLASSIFIER_PATH.exists()
        else "🔴 Classifier Missing"
    )

    st.write(
        "🟢 YOLO26 Ready"
        if YOLO_PATH.exists()
        else "🔴 YOLO26 Missing"
    )

    st.caption("Aerial Object Classification & Detection")


# ============================================================
# 7. COMMON HEADER
# ============================================================

st.markdown("""
<div class="hero">

<h1>🛰️ AeroVision Intelligence Platform</h1>

<p>
AI-Powered Aerial Object Classification and Detection
<br>
Bird vs Drone | Deep Learning & Computer Vision
</p>

</div>
""", unsafe_allow_html=True)


# ============================================================
# 8. DASHBOARD
# ============================================================

if page == "🏠 Dashboard":

    st.markdown(
        "## Welcome to AeroVision"
    )

    st.write(
        """
        AeroVision is an AI-powered computer vision platform
        designed to classify and detect birds and drones in
        aerial images using deep learning models.
        """
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        show_metric("CLASSIFICATION MODEL", "MobileNetV2")

    with col2:
        show_metric("DETECTION MODEL", "YOLO26n")

    with col3:
        show_metric("OBJECT CLASSES", "2")

    st.markdown("### Explore the platform")

    a, b = st.columns(2)

    with a:

        st.markdown("#### 🖼️ Image Classification")

        st.write(
            "Identify whether an uploaded image contains "
            "a Bird or a Drone."
        )

    with b:

        st.markdown("#### 🎯 Object Detection")

        st.write(
            "Locate individual birds and drones using "
            "bounding boxes and confidence scores."
        )

    st.markdown("### Project Applications")

    st.markdown("""
    - Airport bird-strike monitoring
    - Restricted-airspace drone surveillance
    - Wildlife monitoring
    - Aerial image analysis
    - Security and surveillance support
    """)

    st.info(
        "This application provides decision support. "
        "Safety-critical predictions require human verification."
    )


# ============================================================
# 9. IMAGE CLASSIFICATION
# ============================================================

elif page == "🖼️ Image Classification":

    st.markdown("## Bird vs Drone Classification")

    st.write(
        "Upload an image to classify it using the "
        "trained MobileNetV2 Transfer Learning model."
    )

    if not CLASSIFIER_PATH.exists():

        st.error(
            f"Classifier model not found: {CLASSIFIER_PATH}"
        )

    else:

        uploaded_file = st.file_uploader(
            "Upload an aerial image",
            type=["jpg", "jpeg", "png"],
            key="classification_upload"
        )

        if uploaded_file:

            image = Image.open(uploaded_file).convert("RGB")

            col1, col2 = st.columns(2)

            with col1:

                st.markdown("### Uploaded Image")

                st.image(
                    image,
                    use_container_width=True
                )

            with col2:

                st.markdown("### Prediction")

                if st.button(
                    "Analyze Image",
                    type="primary",
                    use_container_width=True
                ):

                    try:

                        with st.spinner("Analyzing image..."):

                            model = load_classifier()

                            label, confidence, probabilities = (
                                classify_image(image, model)
                            )

                        st.session_state["classification_result"] = {
                            "label": label,
                            "confidence": confidence,
                            "probabilities": probabilities
                        }

                    except Exception as e:

                        st.error(f"Prediction failed: {e}")

                result = st.session_state.get(
                    "classification_result"
                )

                if result:

                    label = result["label"].title()

                    if label == "Bird":
                        st.success("🕊️ Predicted Class: Bird")
                    else:
                        st.success("🚁 Predicted Class: Drone")

                    show_metric(
                        "CONFIDENCE SCORE",
                        f"{result['confidence']:.2%}"
                    )

                    st.markdown("### Class Probabilities")

                    probability_df = pd.DataFrame({
                        "Class": [
                            name.title() for name in CLASS_NAMES
                        ],
                        "Probability": result["probabilities"]
                    })

                    st.bar_chart(
                        probability_df.set_index("Class")
                    )

                    st.warning(
                        "Confidence scores are model outputs, "
                        "not necessarily calibrated probabilities."
                    )


# ============================================================
# 10. YOLO26 OBJECT DETECTION
# ============================================================

elif page == "🎯 Object Detection":

    st.markdown("## Bird & Drone Object Detection")

    st.write(
        """
        Upload an image to detect individual birds and drones.
        YOLO26 identifies object locations using bounding boxes.
        """
    )

    if not YOLO_PATH.exists():

        st.error(
            f"YOLO26 weights not found: {YOLO_PATH}"
        )

    else:

        uploaded_file = st.file_uploader(
            "Upload an image for detection",
            type=["jpg", "jpeg", "png"],
            key="detection_upload"
        )

        confidence_threshold = st.slider(
            "Detection Confidence Threshold",
            min_value=0.05,
            max_value=0.95,
            value=0.25,
            step=0.05
        )

        if uploaded_file:

            image = Image.open(uploaded_file).convert("RGB")

            col1, col2 = st.columns(2)

            with col1:

                st.markdown("### Original Image")

                st.image(
                    image,
                    use_container_width=True
                )

            with col2:

                st.markdown("### Detection Output")

                if st.button(
                    "Detect Objects",
                    type="primary",
                    use_container_width=True
                ):

                    try:

                        detector = load_detector()

                        with st.spinner(
                            "Detecting birds and drones..."
                        ):

                            results = detector.predict(
                                source=np.asarray(image),
                                conf=confidence_threshold,
                                verbose=False
                            )

                            result = results[0]

                            annotated = result.plot()

                            annotated = annotated[:, :, ::-1]

                            st.session_state["detection_result"] = {
                                "image": Image.fromarray(annotated),
                                "boxes": result.boxes
                            }

                    except Exception as e:

                        st.error(f"Detection failed: {e}")

                detection = st.session_state.get(
                    "detection_result"
                )

                if detection:

                    st.image(
                        detection["image"],
                        caption="YOLO26 Detection Result",
                        use_container_width=True
                    )

            detection = st.session_state.get(
                "detection_result"
            )

            if detection:

                boxes = detection["boxes"]

                st.markdown("### Detection Details")

                rows = []

                if boxes is not None:

                    for box in boxes:

                        class_id = int(box.cls.item())

                        confidence = float(box.conf.item())

                        coordinates = [
                            round(float(x), 2)
                            for x in box.xyxy[0].tolist()
                        ]

                        names = load_detector().names

                        class_name = (
                            names.get(class_id, str(class_id))
                            if isinstance(names, dict)
                            else names[class_id]
                        )

                        rows.append({
                            "Object": str(class_name).title(),
                            "Confidence": f"{confidence:.2%}",
                            "Bounding Box": str(coordinates)
                        })

                if rows:

                    st.success(
                        f"{len(rows)} object(s) detected."
                    )

                    st.dataframe(
                        pd.DataFrame(rows),
                        use_container_width=True,
                        hide_index=True
                    )

                else:

                    st.warning(
                        "No objects detected above the selected "
                        "confidence threshold."
                    )

                buffer = io.BytesIO()

                detection["image"].save(
                    buffer,
                    format="PNG"
                )

                st.download_button(
                    "⬇️ Download Detection Image",
                    data=buffer.getvalue(),
                    file_name="bird_drone_detection.png",
                    mime="image/png"
                )


# ============================================================
# 11. MODEL PERFORMANCE
# ============================================================

elif page == "📊 Model Performance":

    st.markdown("## Model Evaluation & Comparison")

    if COMPARISON_PATH.exists():

        comparison = pd.read_csv(COMPARISON_PATH)

        st.markdown("### Overall Model Comparison")

        st.dataframe(
            comparison,
            use_container_width=True,
            hide_index=True
        )

        st.markdown("### Classification Model Comparison")

        classification = comparison[
            comparison["Task"] == "Image Classification"
        ]

        if not classification.empty:

            st.bar_chart(
                classification.set_index("Model")[
                    ["Primary_Score", "Secondary_Score"]
                ]
            )

            best = classification.sort_values(
                "Secondary_Score",
                ascending=False
            ).iloc[0]

            st.success(
                f"Best Classification Model: {best['Model']}"
            )

            st.write(
                f"Test Accuracy: {best['Primary_Score']:.2%}"
            )

            st.write(
                f"Macro F1: {best['Secondary_Score']:.2%}"
            )

        st.markdown("### YOLO26 Object Detection")

        detection = comparison[
            comparison["Task"] == "Object Detection"
        ]

        if not detection.empty:

            row = detection.iloc[0]

            c1, c2, c3 = st.columns(3)

            with c1:
                show_metric(
                    "mAP@50",
                    f"{row['Primary_Score']:.2%}"
                )

            with c2:
                show_metric(
                    "Precision",
                    f"{row['Precision']:.2%}"
                )

            with c3:
                show_metric(
                    "Recall",
                    f"{row['Recall']:.2%}"
                )

            st.write(
                f"mAP@50–95: {row['Secondary_Score']:.2%}"
            )

    else:

        st.warning(
            "Overall model comparison CSV was not found. "
            "Run the evaluation cells in Colab first."
        )

    # Additional YOLO metrics
    yolo_metrics = load_json(YOLO_METRICS_PATH)

    if yolo_metrics:

        st.markdown("### Detailed YOLO26 Metrics")

        c1, c2, c3, c4 = st.columns(4)

        for col, label, key in zip(
            [c1, c2, c3, c4],
            ["mAP@50", "mAP@50-95", "Precision", "Recall"],
            ["mAP50", "mAP50_95", "Precision", "Recall"]
        ):

            with col:

                value = yolo_metrics.get(key)

                show_metric(
                    label,
                    f"{float(value):.2%}"
                    if value is not None else "N/A"
                )

    st.markdown("### Classification Evaluation Plots")

    plot_files = list(
        CLASSIFICATION_DIR.glob("*.png")
    )

    if plot_files:

        for plot in plot_files:

            with st.expander(
                plot.stem.replace("_", " ").title()
            ):

                st.image(
                    str(plot),
                    use_container_width=True
                )

    else:

        st.info(
            "Classification evaluation plots are not available."
        )

    st.info(
        "Classification accuracy and detection mAP evaluate "
        "different tasks and should not be compared directly."
    )


# ============================================================
# 12. PROJECT INFORMATION
# ============================================================

elif page == "📘 Project Information":

    st.markdown("## About the Project")

    st.write(
        """
        Aerial Object Classification & Detection is an end-to-end
        computer vision project that distinguishes birds from drones
        in aerial images.
        """
    )

    st.markdown("### Models Used")

    st.markdown("""
    **1. Custom CNN**
    - Baseline image classification model.
    - Learns image features from the project dataset.

    **2. MobileNetV2**
    - Transfer-learning classification model.
    - Selected as the best-performing classifier.

    **3. YOLO26n**
    - Object detection model.
    - Identifies objects and their locations.
    """)

    st.markdown("### Business Applications")

    st.markdown("""
    - Airport bird activity monitoring.
    - Drone surveillance.
    - Wildlife observation.
    - Restricted airspace monitoring.
    - Security support systems.
    """)

    st.markdown("### Technologies")

    st.write(
        "Python | TensorFlow | Keras | Ultralytics YOLO26 | "
        "OpenCV | NumPy | Pandas | Streamlit"
    )

    st.markdown("### Model Limitations")

    st.write(
        """
        Model performance depends on dataset quality and image
        conditions. Real-world use requires additional validation
        under different lighting, weather, camera angles and distances.
        Human verification is recommended for critical decisions.
        """
    )


# ============================================================
# 13. FOOTER
# ============================================================

st.divider()

st.markdown(
    """
    <center>
    <p style="color:gray;">
    AeroVision | Aerial Bird & Drone Classification and Detection
    <br>
    Deep Learning & Computer Vision Project
    </p>
    </center>
    """,
    unsafe_allow_html=True
)
