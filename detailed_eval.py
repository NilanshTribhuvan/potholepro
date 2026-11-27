from ultralytics import YOLO
import cv2
import os

if __name__ == '__main__':
    model = YOLO(r"C:\potholepro\runs\detect\pothole_model6\weights\best.pt")

    TEST_DIR = r"C:\potholepro\pothole-dataset\test\images"

    tp = 0  # True Positives
    fp = 0  # False Positives
    fn = 0  # False Negatives
    total_conf = []
    image_results = []

    image_files = [f for f in os.listdir(TEST_DIR)
                   if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

    print(f"Running on {len(image_files)} test images...\n")

    for img_file in image_files:
        img_path = os.path.join(TEST_DIR, img_file)

        # Get label path
        label_path = img_path.replace('images', 'labels').rsplit('.', 1)[0] + '.txt'

        # Run prediction
        results = model(img_path, conf=0.40, iou=0.45, verbose=False)

        pred_count = len(results[0].boxes)
        confidences = [float(b.conf[0]) for b in results[0].boxes]
        total_conf.extend(confidences)

        # Count ground truth boxes
        gt_count = 0
        if os.path.exists(label_path):
            with open(label_path) as f:
                gt_count = len(f.readlines())

        # Simple TP/FP/FN count
        matched = min(pred_count, gt_count)
        tp += matched
        fp += max(0, pred_count - gt_count)
        fn += max(0, gt_count - pred_count)

        image_results.append({
            "file": img_file,
            "predicted": pred_count,
            "ground_truth": gt_count,
            "avg_conf": sum(confidences)/len(confidences) if confidences else 0
        })

    # Calculate metrics
    precision  = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall     = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1         = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    accuracy   = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0
    avg_conf   = sum(total_conf) / len(total_conf) if total_conf else 0

    print("============ EVALUATION RESULTS ============")
    print(f"Total images tested : {len(image_files)}")
    print(f"True Positives (TP) : {tp}")
    print(f"False Positives (FP): {fp}")
    print(f"False Negatives (FN): {fn}")
    print(f"--------------------------------------------")
    print(f"Precision           : {precision:.4f}  ({precision*100:.1f}%)")
    print(f"Recall              : {recall:.4f}  ({recall*100:.1f}%)")
    print(f"F1 Score            : {f1:.4f}  ({f1*100:.1f}%)")
    print(f"Accuracy (IoU-based): {accuracy:.4f}  ({accuracy*100:.1f}%)")
    print(f"Avg Confidence      : {avg_conf:.4f}  ({avg_conf*100:.1f}%)")
    print("============================================\n")

    # Show worst performing images
    print("--- Images with most False Positives ---")
    fp_images = sorted(image_results,
                       key=lambda x: max(0, x['predicted'] - x['ground_truth']),
                       reverse=True)
    for r in fp_images[:5]:
        diff = r['predicted'] - r['ground_truth']
        if diff > 0:
            print(f"  {r['file']}: predicted {r['predicted']}, actual {r['ground_truth']} (+{diff} FP)")

    print("\n--- Images with most False Negatives ---")
    fn_images = sorted(image_results,
                       key=lambda x: max(0, x['ground_truth'] - x['predicted']),
                       reverse=True)
    for r in fn_images[:5]:
        diff = r['ground_truth'] - r['predicted']
        if diff > 0:
            print(f"  {r['file']}: predicted {r['predicted']}, actual {r['ground_truth']} (-{diff} FN)")