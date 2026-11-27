from ultralytics import YOLO

if __name__ == '__main__':
    model = YOLO("yolov8n.pt")

    results = model.train(
        data=r"C:\potholepro\pothole-dataset\data.yaml",
        epochs=50,
        imgsz=640,
        batch=16,
        name="pothole_model",
        device="0"
    )

    print("Training complete!")
    print("Best model saved at: runs/detect/pothole_model/weights/best.pt")