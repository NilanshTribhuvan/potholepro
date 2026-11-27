from ultralytics import YOLO

if __name__ == '__main__':
    model = YOLO(r"C:\potholepro\runs\detect\pothole_model6\weights\best.pt")

    metrics = model.val(
        data=r"C:\potholepro\pothole-dataset\data.yaml",
        imgsz=640,
        conf=0.40,
        iou=0.45,
        device="0",
        plots=True,       # ← generates all charts automatically
        save_json=True,
    )

    print("\n========== MODEL METRICS ==========")
    print(f"mAP@50:           {metrics.box.map50:.4f}  ({metrics.box.map50*100:.1f}%)")
    print(f"mAP@50-95:        {metrics.box.map:.4f}  ({metrics.box.map*100:.1f}%)")
    print(f"Precision:        {metrics.box.mp:.4f}  ({metrics.box.mp*100:.1f}%)")
    print(f"Recall:           {metrics.box.mr:.4f}  ({metrics.box.mr*100:.1f}%)")
    print(f"F1 Score:         {(2 * metrics.box.mp * metrics.box.mr / (metrics.box.mp + metrics.box.mr)):.4f}")
    print(f"Classes:          {metrics.box.nc}")
    print("====================================\n")

    print("All plots saved to: runs/val/")