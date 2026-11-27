import cv2
import os
from ultralytics import YOLO

if __name__ == "__main__":
    model = YOLO(r"C:\potholepro\runs\detect\pothole_model6\weights\best.pt")

    input_video = r"C:\potholepro - test\uploads\7e1b9d61_input.mp4"
    output_path = r"C:\potholepro - test\outputs\output.avi"

    os.makedirs(r"C:\potholepro - test\outputs", exist_ok=True)

    cap    = cv2.VideoCapture(input_video)
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps    = cap.get(cv2.CAP_PROP_FPS)
    if fps == 0:
        fps = 25
    total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"Video opened: {cap.isOpened()} | Frames: {total} | FPS: {fps}")

    out = cv2.VideoWriter(output_path,
                          cv2.VideoWriter_fourcc(*"MJPG"),
                          fps, (width, height))

    if not out.isOpened():
        print("VideoWriter failed to open")
        cap.release()
        exit(1)

    print(f"Writing to {output_path}")

    LANE_WIDTH_CM = 350
    minor = moderate = critical = frame_count = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1
        results = model(frame, conf=0.40, iou=0.45, verbose=False)
        h, w = frame.shape[:2]
        px_per_cm = w / LANE_WIDTH_CM

        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])
                w_cm = round((x2 - x1) / px_per_cm, 1)
                h_cm = round((y2 - y1) / px_per_cm, 1)
                area = round(w_cm * h_cm, 1)
                if area < 100:
                    severity = "Minor";   color = (0, 255, 80);   minor    += 1
                elif area < 500:
                    severity = "Moderate"; color = (0, 165, 255); moderate += 1
                else:
                    severity = "Critical"; color = (0, 0, 255);   critical += 1
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, f"Pothole {conf:.0%}", (x1, y1 - 22),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
                cv2.putText(frame, f"{w_cm}x{h_cm}cm | {severity}", (x1, y1 - 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

        out.write(frame)
        print(f"Frame {frame_count}/{total} | Minor:{minor} Moderate:{moderate} Critical:{critical}", end="\r")

    cap.release()
    out.release()

    print(f"\nOutput file size : {os.path.getsize(output_path)} bytes")
    print(f"\n===== SUMMARY =====")
    print(f"Total frames     : {frame_count}")
    print(f"Minor potholes   : {minor}")
    print(f"Moderate potholes: {moderate}")
    print(f"Critical potholes: {critical}")
    print(f"Output saved to  : {output_path}")
