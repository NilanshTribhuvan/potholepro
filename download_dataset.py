from roboflow import Roboflow

rf = Roboflow(api_key="YOUR_API_KEY")  # ← your Roboflow API key
project = rf.workspace("aegis").project("pothole-detection-i00zy")
version = project.version(2)
dataset = version.download("yolov8")

print("Dataset downloaded to:", dataset.location)