# Aerial-Object-Classification-Detection
Aerial Object Classification &amp; Detection is a deep learning-based computer vision project that classifies aerial images as Bird or Drone using CNN and MobileNetV2 and detects objects using YOLO26n. MobileNetV2 achieved 97.67% test accuracy, while YOLO26n achieved 83.91% mAP@50.  Technologies: Python, TensorFlow, Keras, CNN, MobileNetV2, YOLO26n etc

## Project Overview
This project uses Deep Learning and Computer Vision to classify aerial images into Bird and Drone categories and detect their locations using YOLO26n.

## Dataset

The datasets are hosted on Google Drive due to their large file sizes.

### 1. Image Classification Dataset
- [Download Classification Dataset](https://drive.google.com/drive/folders/1fikQYu0yrWcVRbQYhfwy7HnHojP95YyX?usp=sharing)

### 2. Object Detection Dataset
- [Download Object Detection Dataset](https://drive.google.com/drive/folders/1wovmZXdv-TGgNAsRCMC5DVraHaDOt8Zp?usp=sharing)

**Note:** Download the datasets and extract them into their respective folders before running the notebook.

## Models Used
- Custom CNN
- MobileNetV2 (Transfer Learning)
- YOLO26n (Object Detection)

## Model Performance
- MobileNetV2 Test Accuracy: 97.67%
- YOLO26n mAP@50: 83.91%

## Streamlit Web Application

The project includes an interactive Streamlit interface that allows users to:

- Upload aerial images.
- Classify images as Bird or Drone.
- Detect objects using YOLO26n.
- View prediction confidence scores.
- Visualize detected objects with bounding boxes.
- Explore model performance and project information.

### Application Preview

![Streamlit Application Preview](screenshots/streamlit_interface.png)

### Run the Application

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Technologies Used
Python, TensorFlow, Keras, CNN, MobileNetV2, YOLO26n, OpenCV, Google Colab.

## Author

-Aarti Vaibhav Mali
