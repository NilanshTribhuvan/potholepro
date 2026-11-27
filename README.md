# 🕳️ PotholePro – AI-Based Pothole Detection

PotholePro is an AI-powered road damage detection system built using **YOLOv8, Flask, and OpenCV**. It identifies potholes in road images and videos, generating annotated outputs with bounding boxes, confidence scores, estimated dimensions, and severity classifications.

The system combines deep learning-based object detection with image and video processing to provide a practical approach to identifying road damage.

## ✨ Features

- **Image Detection:** Detect potholes in uploaded road images.
- **Video Detection:** Process videos frame by frame to identify potholes.
- **Severity Classification:** Categorize detected potholes as Minor, Moderate, or Critical.
- **Bounding Box Visualization:** Highlight detected potholes using color-coded bounding boxes.
- **Confidence Scores:** Display the model's confidence for each detection.
- **Size Estimation:** Estimate pothole width, height, and area.
- **Interactive Web Interface:** Upload images and videos through a browser-based interface.
- **Custom-Trained Model:** Perform detection using trained YOLOv8 weights.

---

## 🖥️ Application Demonstration

PotholePro provides a browser-based interface for uploading road images and videos and viewing the processed results.
The stock road video used for testing and demonstrating PotholePro was sourced from Envato Elements.

### Image Detection

<!-- Add your actual image upload and annotated detection screenshots here -->

![Image Detection](assets/screenshots/image_detection.jpeg)

### Video Detection

<!-- Add your actual video upload and processed output screenshots here -->

![Video Detection](assets/screenshots/video_detection.png)

---

## 🏗️ System Architecture

PotholePro follows a frontend-backend architecture. The frontend communicates with a Flask application, which performs inference using the trained YOLOv8 model.

![System Architecture](docs/diagrams/01_system_architecture.png)

### Detection Pipeline

1. The user uploads an image or video through the frontend.
2. Flask receives the uploaded file.
3. OpenCV handles image decoding or video frame extraction.
4. The trained YOLOv8 model performs pothole detection.
5. Detection results provide bounding boxes and confidence scores.
6. Python estimates pothole dimensions and classifies severity.
7. OpenCV annotates the image or video frames.
8. The processed output is returned to the user.

---

## 🖼️ Image Detection Workflow

![Image Detection Workflow](docs/diagrams/02_image_detection_flow.png)

The image detection workflow processes an uploaded road image through the following stages:

1. The user selects an image through the frontend.
2. JavaScript sends the image to the Flask backend using an HTTP POST request.
3. Flask receives the uploaded image.
4. OpenCV decodes the image into an array.
5. The YOLOv8 model performs inference.
6. The model identifies potholes and returns bounding-box coordinates and confidence scores.
7. The backend estimates dimensions and assigns severity categories.
8. OpenCV draws bounding boxes and labels on the image.
9. The annotated image is encoded and returned as part of a JSON response.
10. The frontend displays the annotated image and detection details.

---

## 🎥 Video Detection Workflow

![Video Detection Workflow](docs/diagrams/03_video_detection_flow.png)

Video detection uses a frame-by-frame processing approach.

1. The user uploads a video through the frontend.
2. Flask receives and saves the uploaded video.
3. OpenCV opens the video using `VideoCapture`.
4. Video properties such as width, height, and FPS are retrieved.
5. Individual frames are extracted in a loop.
6. Each frame is passed to the YOLOv8 model.
7. Detected potholes are processed and classified by severity.
8. OpenCV draws bounding boxes and labels on each frame.
9. `VideoWriter` combines the processed frames into an annotated output video.
10. The generated video is returned to the user for download.

---

## 🧠 Model Training Workflow

![Model Training Workflow](docs/diagrams/04_model_training_workflow.png)

PotholePro uses a custom-trained YOLOv8 model for pothole detection.

The training workflow involves:

1. Preparing the pothole detection dataset.
2. Loading the pretrained YOLOv8n model.
3. Training the model using annotated images.
4. Evaluating the trained model.
5. Selecting the best-performing model weights.
6. Loading the selected `best.pt` weights into the Flask application for inference.

The trained model is stored in:

```text
models/
└── best.pt
```

### Model Evaluation

The project includes separate evaluation scripts:

- `evaluate.py` – Evaluates model performance using detection metrics.
- `detailed_eval.py` – Performs additional per-image detection analysis.

---

## 📏 Pothole Size and Severity Estimation

After pothole detection, the system uses bounding-box coordinates to estimate the dimensions of each detected pothole.

The implementation assumes that the image width represents a 3.5-metre road lane.

```python
px_per_cm = frame_width / 350

width_cm = box_width_px / px_per_cm
height_cm = box_height_px / px_per_cm

area_cm2 = width_cm * height_cm
```

The estimated area is used to classify pothole severity.

| Area | Severity | Bounding Box |
|---|---|---|
| Below 100 cm² | Minor | 🟢 Green |
| 100 to below 500 cm² | Moderate | 🟠 Orange |
| 500 cm² or more | Critical | 🔴 Red |

These categories provide an approximate indication of pothole severity based on the implemented classification thresholds.

---

## 🧩 Project Components

![Component Diagram](docs/diagrams/05_component_diagram.png)

| File | Description |
|---|---|
| `app.py` | Flask backend and API endpoints |
| `pothole_detection_ui.html` | Frontend built using HTML, CSS, and JavaScript |
| `models/best.pt` | Custom-trained YOLOv8 model weights |
| `train.py` | Model training |
| `evaluate.py` | Model evaluation |
| `detailed_eval.py` | Detailed evaluation |
| `detect_video.py` | Standalone video detection |
| `realtime.py` | Webcam-based detection |
| `download_dataset.py` | Dataset download utility |
| `test_codecs.py` | OpenCV video codec testing |

---

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Backend development and model processing |
| YOLOv8 | Pothole object detection |
| Ultralytics | Model training and inference |
| PyTorch | Deep learning framework |
| Flask | Backend API and request handling |
| Flask-CORS | Cross-origin request handling |
| OpenCV | Image processing, annotation, and video handling |
| NumPy | Numerical and array operations |
| HTML, CSS, JavaScript | Frontend interface |

---

## 🚀 Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/NilanshTribhuvan/potholepro.git
cd potholepro
```

### 2. Download Model Weights

If `best.pt` is tracked using Git LFS, install Git LFS and retrieve the model:

```bash
git lfs install
git lfs pull
```

### 3. Create a Virtual Environment

```bash
python -m venv pothole_env311
```

Activate it on Windows:

```powershell
.\pothole_env311\Scripts\Activate.ps1
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Configure Model and Output Paths

Ensure the paths in `app.py` point to the corresponding locations on your computer.

The trained model is located at:

```text
models/best.pt
```

### 6. Start the Flask Application

```bash
python app.py
```

The backend runs at:

```text
http://localhost:5000
```

### 7. Open the Frontend

Open `pothole_detection_ui.html` in your browser.

Select an image or video, configure the detection thresholds, and click **Run Detection**.

- **Image:** The annotated image and detection details are displayed on the page.
- **Video:** The processed AVI video is downloaded after detection.

---

## 🌐 API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Check application and model status |
| `GET` | `/model/info` | Retrieve model information |
| `POST` | `/detect/image` | Perform image-based pothole detection |
| `POST` | `/detect/video` | Perform video-based pothole detection |

### Image Detection Request

The image endpoint accepts multipart form data:

- `file` – Uploaded image.
- `confidence` – Detection confidence threshold.
- `iou` – Intersection over Union threshold.

It returns JSON containing the detection count, detection details, and annotated image.

### Video Detection Request

The video endpoint accepts the uploaded video and detection thresholds. It returns the processed AVI video with detection statistics in the response headers.

---

## 📚 What I Learned

Working on PotholePro provided practical experience in integrating machine learning, computer vision, backend development, and frontend technologies into a complete application.

### Machine Learning and Computer Vision

- Understanding YOLOv8 architecture and object detection.
- Preparing annotated datasets for model training.
- Training and evaluating custom object detection models.
- Understanding bounding boxes, confidence scores, and detection thresholds.
- Applying OpenCV for image processing and video frame manipulation.

### Backend Development

- Building REST API endpoints using Flask.
- Handling multipart file uploads.
- Integrating a trained machine learning model with a backend application.
- Returning processed images and video files through HTTP responses.

### Video Processing

- Understanding frame-by-frame video processing.
- Working with OpenCV `VideoCapture` and `VideoWriter`.
- Handling video properties such as FPS, resolution, and codecs.
- Generating annotated videos from model predictions.

### Frontend and Backend Integration

- Connecting an HTML, CSS, and JavaScript frontend to a Python backend.
- Sending files using JavaScript `FormData` and HTTP requests.
- Handling JSON responses and displaying detection results dynamically.

### Development and Problem Solving

- Debugging model loading and dependency issues.
- Working with CPU and CUDA-enabled PyTorch environments.
- Managing trained model weights and project files.
- Organizing and documenting a machine learning project using Git and GitHub.

---

## 👥 Contributors

This project was collaboratively developed by:

- **Shubham Kalashetty** – [GitHub](https://github.com/shubh-07-lk)
- **Godina Harshavardhini** – [GitHub](https://github.com/godina-harshavardhini)
- **M.R.Vigneshwar** – [GitHub](https://github.com/vigneshwarmr)
- **Nilansh Tribhuvan** – [GitHub](https://github.com/NilanshTribhuvan)

---

**PotholePro – Making road damage detection smarter with computer vision.**