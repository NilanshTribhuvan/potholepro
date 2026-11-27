import cv2
from ultralytics import YOLO

if __name__ == '__main__':

    # Load model
    model = YOLO(r"C:\potholepro\runs\detect\pothole_model6\weights\best.pt")

    LANE_WIDTH_CM = 350

    # 0 = default webcam, change to 1/2 for external camera
    # For video file use: cv2.VideoCapture(r"C:\potholepro\road.mp4")
    cap = cv2.VideoCapture(0)

    # Set resolution
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)

    print("✅ Realtime detection started")
    print("Press Q to quit")

    minor = moderate = critical = frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Camera not found!")
            break

        frame_count += 1
        h, w        = frame.shape[:2]
        px_per_cm   = w / LANE_WIDTH_CM

        # ── Run model ──────────────────────────────────────────
        results = model(frame, conf=0.40, iou=0.45, verbose=False)

        # ── Draw detections + size estimation ──────────────────
        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])

                # Size estimation
                w_cm  = round((x2 - x1) / px_per_cm, 1)
                h_cm  = round((y2 - y1) / px_per_cm, 1)
                area  = round(w_cm * h_cm, 1)

                # Severity
                if area < 100:
                    severity = "Minor"
                    color    = (0, 255, 80)
                    minor   += 1
                elif area < 500:
                    severity = "Moderate"
                    color    = (0, 165, 255)
                    moderate += 1
                else:
                    severity = "Critical"
                    color    = (0, 0, 255)
                    critical += 1

                # Bounding box
                cv2.rectangle(frame,
                              (x1, y1), (x2, y2),
                              color, 2)

                # Label line 1
                label1 = f"Pothole {conf:.0%}"
                label2 = f"{w_cm}x{h_cm}cm | {severity}"

                cv2.putText(frame, label1,
                            (x1, y1 - 22),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.55, color, 2)
                cv2.putText(frame, label2,
                            (x1, y1 - 6),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.45, color, 1)

        # ── HUD overlay ────────────────────────────────────────
        cv2.rectangle(frame, (0, 0), (320, 110), (0, 0, 0), -1)
        cv2.putText(frame, f"Frame     : {frame_count}",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255,255,255), 1)
        cv2.putText(frame, f"Minor     : {minor}",
                    (10, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0,255,80), 1)
        cv2.putText(frame, f"Moderate  : {moderate}",
                    (10, 71), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0,165,255), 1)
        cv2.putText(frame, f"Critical  : {critical}",
                    (10, 94), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0,0,255), 1)

        # ── Show frame ─────────────────────────────────────────
        cv2.imshow("PotholeAI — Realtime Detection", frame)

        # Q to quit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

    print(f"\n===== SESSION SUMMARY =====")
    print(f"Total frames     : {frame_count}")
    print(f"Minor potholes   : {minor}")
    print(f"Moderate potholes: {moderate}")
    print(f"Critical potholes: {critical}")