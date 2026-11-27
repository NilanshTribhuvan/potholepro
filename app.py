from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
from ultralytics import YOLO
import cv2
import numpy as np
import base64
import os
import uuid
import torch

app = Flask(__name__)
CORS(app)

# ── Load your trained model ──────────────────────────────────────────
MODEL_PATH = r"C:\potholepro\models\best.pt"
model = YOLO(MODEL_PATH)
print(f"✅ Model loaded from {MODEL_PATH}")

UPLOAD_FOLDER = r"C:\potholepro - test\uploads"
OUTPUT_FOLDER = r"C:\potholepro - test\outputs"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)


# ── Helper: draw boxes on frame ──────────────────────────────────────
def draw_detections(frame, results):
    h, w = frame.shape[:2]

    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf  = float(box.conf[0])
            size  = estimate_size(x1, y1, x2, y2, w, h)

            color = (0, 255, 80)
            if size["severity"] == "Moderate":
                color = (0, 165, 255)
            elif size["severity"] == "Critical":
                color = (0, 0, 255)

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            label1 = f"Pothole {conf:.0%}"
            label2 = f"{size['width_cm']}x{size['height_cm']}cm | {size['severity']}"

            (tw1, th1), _ = cv2.getTextSize(label1, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 2)
            (tw2, th2), _ = cv2.getTextSize(label2, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            box_top = max(y1 - th1 - th2 - 16, 0)

            cv2.rectangle(frame,
                          (x1, box_top),
                          (x1 + max(tw1, tw2) + 10, y1),
                          color, -1)

            cv2.putText(frame, label1,
                        (x1 + 4, box_top + th1 + 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 0, 0), 2)

            cv2.putText(frame, label2,
                        (x1 + 4, y1 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)

    return frame


# ── SIZE ESTIMATION ──────────────────────────────────────────────────
def estimate_size(x1, y1, x2, y2, frame_width, frame_height):
    LANE_WIDTH_CM = 350
    px_per_cm     = frame_width / LANE_WIDTH_CM

    width_cm  = round((x2 - x1) / px_per_cm, 1)
    height_cm = round((y2 - y1) / px_per_cm, 1)
    area_cm2  = round(width_cm * height_cm, 1)

    if area_cm2 < 100:
        severity = "Minor"
    elif area_cm2 < 500:
        severity = "Moderate"
    else:
        severity = "Critical"

    return {
        "width_cm":  width_cm,
        "height_cm": height_cm,
        "area_cm2":  area_cm2,
        "severity":  severity
    }


# ── Helper: frame → base64 string ───────────────────────────────────
def frame_to_base64(frame):
    _, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return base64.b64encode(buffer).decode('utf-8')


# ════════════════════════════════════════════════════════════════════
# ROUTE 1 — Health check
# ════════════════════════════════════════════════════════════════════
@app.route('/health', methods=['GET'])
def health():
    return jsonify({
        "status": "ok",
        "model":  MODEL_PATH,
        "device": "CUDA:0" if torch.cuda.is_available() else "CPU"
    })


# ════════════════════════════════════════════════════════════════════
# ROUTE 2 — Image detection
# ════════════════════════════════════════════════════════════════════
@app.route('/detect/image', methods=['POST'])
def detect_image():
    if 'file' not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file       = request.files['file']
    confidence = float(request.form.get('confidence', 0.40))
    iou        = float(request.form.get('iou', 0.45))

    img_bytes = np.frombuffer(file.read(), np.uint8)
    frame     = cv2.imdecode(img_bytes, cv2.IMREAD_COLOR)

    if frame is None:
        return jsonify({"error": "Could not read image"}), 400

    h, w    = frame.shape[:2]
    results = model(frame, conf=confidence, iou=iou)
    detections = []

    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            size = estimate_size(x1, y1, x2, y2, w, h)

            detections.append({
                "label":      "Pothole",
                "confidence": round(conf, 4),
                "bbox": {
                    "x1": x1, "y1": y1,
                    "x2": x2, "y2": y2,
                    "width":  x2 - x1,
                    "height": y2 - y1
                },
                "width_cm":  size["width_cm"],
                "height_cm": size["height_cm"],
                "area_cm2":  size["area_cm2"],
                "severity":  size["severity"]
            })

    annotated = draw_detections(frame.copy(), results)
    img_b64   = frame_to_base64(annotated)

    return jsonify({
        "count":      len(detections),
        "detections": detections,
        "image_b64":  img_b64
    })


# ════════════════════════════════════════════════════════════════════
# ROUTE 3 — Video detection
# POST /detect/video
# Returns: annotated .avi file download + stats as response headers
# ════════════════════════════════════════════════════════════════════
@app.route('/detect/video', methods=['POST'])
def detect_video():
    if 'file' not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file       = request.files['file']
    confidence = float(request.form.get('confidence', 0.40))
    iou        = float(request.form.get('iou', 0.45))

    uid         = str(uuid.uuid4())[:8]
    input_path  = os.path.join(UPLOAD_FOLDER, f"{uid}_input.mp4")
    output_path = os.path.join(OUTPUT_FOLDER, f"{uid}_output.avi")

    file.save(input_path)

    cap = cv2.VideoCapture(input_path)
    try:
        width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps    = cap.get(cv2.CAP_PROP_FPS)
        if fps == 0:
            fps = 25

        out = cv2.VideoWriter(output_path,
                              cv2.VideoWriter_fourcc(*'MJPG'),
                              fps, (width, height))

        if not out.isOpened():
            return jsonify({"error": "VideoWriter failed to open"}), 500

        total_detections = 0
        minor    = 0
        moderate = 0
        critical = 0
        frame_count = 0

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            frame_count += 1
            h, w = frame.shape[:2]
            results = model(frame, conf=confidence, iou=iou, verbose=False)

            for r in results:
                for box in r.boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    size = estimate_size(x1, y1, x2, y2, w, h)
                    total_detections += 1
                    if size["severity"] == "Minor":
                        minor += 1
                    elif size["severity"] == "Moderate":
                        moderate += 1
                    elif size["severity"] == "Critical":
                        critical += 1

            annotated = draw_detections(frame.copy(), results)
            out.write(annotated)
            print(f"Frame {frame_count} | Detections: {total_detections}", end="\r")

    finally:
        cap.release()
        out.release()
        if os.path.exists(input_path):
            os.remove(input_path)

    print(f"\n✅ Done! Total:{total_detections} Minor:{minor} Moderate:{moderate} Critical:{critical}")

    response = send_file(
        output_path,
        mimetype='video/x-msvideo',
        as_attachment=True,
        download_name=f"{uid}_output.avi"
    )
    response.headers['X-Total-Detections'] = total_detections
    response.headers['X-Minor']    = minor
    response.headers['X-Moderate'] = moderate
    response.headers['X-Critical'] = critical
    return response


# ════════════════════════════════════════════════════════════════════
# ROUTE 4 — Model info
# ════════════════════════════════════════════════════════════════════
@app.route('/model/info', methods=['GET'])
def model_info():
    return jsonify({
        "model_path": MODEL_PATH,
        "task":       "object detection",
        "classes":    model.names,
        "imgsz":      640,
        "framework":  "YOLOv8 + Ultralytics"
    })


# ════════════════════════════════════════════════════════════════════
# START SERVER
# ════════════════════════════════════════════════════════════════════
if __name__ == '__main__':
    print("🚀 Starting PotholeAI Flask server...")
    print("📡 API running at http://localhost:5000")
    app.run(host='0.0.0.0', port=5000, debug=False)