
import streamlit as st
from ultralytics import YOLO
from PIL import Image, ImageDraw, ImageFont, ImageOps
from pathlib import Path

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
    "Upload an image to detect birds and drones using your trained YOLO26 model."
)

# --------------------------------------------------
# Model configuration
# --------------------------------------------------
MODEL_PATH = Path(__file__).parent / "yolo26n.pt"


@st.cache_resource
def load_model():
    """Load the trained YOLO26 model once and cache it."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH.name}. "
            "Please add yolo26n.pt to your GitHub repository root."
        )

    return YOLO(str(MODEL_PATH))


# --------------------------------------------------
# Load model
# --------------------------------------------------
try:
    with st.spinner("Loading YOLO26 model..."):
        model = load_model()

    st.success("YOLO26 model loaded successfully!")

except Exception as error:
    st.error("Unable to load the YOLO26 model.")
    st.exception(error)
    st.stop()


# --------------------------------------------------
# Sidebar settings
# --------------------------------------------------
st.sidebar.header("Detection Settings")

confidence = st.sidebar.slider(
    "Confidence Threshold",
    min_value=0.10,
    max_value=1.00,
    value=0.25,
    step=0.05
)

image_size = st.sidebar.select_slider(
    "Image Size",
    options=[320, 416, 512, 640, 768, 1024],
    value=640
)

# --------------------------------------------------
# Image upload
# --------------------------------------------------
uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png", "webp"]
)

if uploaded_file is not None:

    try:
        image = Image.open(uploaded_file)
        image = ImageOps.exif_transpose(image).convert("RGB")

        st.subheader("Uploaded Image")
        st.image(image, use_container_width=True)

        if st.button("Detect Objects", type="primary"):

            with st.spinner("Detecting birds and drones..."):

                results = model.predict(
                    source=image,
                    conf=confidence,
                    imgsz=image_size,
                    device="cpu",
                    verbose=False
                )

            result = results[0]

            # Create a copy for drawing detections
            annotated_image = image.copy()
            draw = ImageDraw.Draw(annotated_image)

            detections = []

            if result.boxes is not None:

                for box in result.boxes:

                    class_id = int(box.cls.item())
                    score = float(box.conf.item())

                    # Read class name from the trained model
                    if isinstance(model.names, dict):
                        class_name = model.names.get(
                            class_id, str(class_id)
                        )
                    else:
                        class_name = model.names[class_id]

                    class_name = str(class_name).strip()

                    x1, y1, x2, y2 = map(
                        int, box.xyxy[0].tolist()
                    )

                    label = f"{class_name}: {score:.2%}"

                    # Draw bounding box and label
                    draw.rectangle(
                        [x1, y1, x2, y2],
                        outline="red",
                        width=3
                    )

                    try:
                        font = ImageFont.truetype(
                            "DejaVuSans.ttf", 16
                        )
                    except OSError:
                        font = ImageFont.load_default()

                    text_box = draw.textbbox(
                        (x1, y1), label, font=font
                    )

                    draw.rectangle(
                        text_box,
                        fill="red"
                    )

                    draw.text(
                        (x1, y1),
                        label,
                        fill="white",
                        font=font
                    )

                    detections.append({
                        "Detected Object": class_name,
                        "Confidence": f"{score:.2%}",
                        "Confidence Score": round(score, 4)
                    })

            # ------------------------------------------
            # Display results
            # ------------------------------------------
            st.subheader("Detection Results")

            col1, col2 = st.columns(2)

            with col1:
                st.image(
                    annotated_image,
                    caption="YOLO26 Detection Output",
                    use_container_width=True
                )

            with col2:
                if detections:

                    st.success(
                        f"Detected {len(detections)} object(s)."
                    )

                    for item in detections:
                        st.markdown(
                            f"**{item['Detected Object']}**"
                        )
                        st.metric(
                            "Confidence",
                            item["Confidence"]
                        )

                    st.subheader("Detection Summary")

                    st.dataframe(
                        [
                            {
                                "Object": item["Detected Object"],
                                "Confidence": item["Confidence"]
                            }
                            for item in detections
                        ],
                        use_container_width=True,
                        hide_index=True
                    )

                else:
                    st.warning(
                        "No objects detected. Try lowering the "
                        "confidence threshold."
                    )

    except Exception as error:
        st.error("An error occurred while processing the image.")
        st.exception(error)

else:
    st.info("Please upload an image to begin detection.")

# --------------------------------------------------
# Footer
# --------------------------------------------------
st.divider()
st.caption(
    "Aerial Object Classification & Detection | "
    "YOLO26 | Bird vs Drone"
)
