import os
import torch
from ultralytics import YOLO
import matplotlib.pyplot as plt
import cv2
from pathlib import Path

# Clear any existing GPU memory
torch.cuda.empty_cache()

# Configuration
MODEL_PATH = "/home/ubuntu/thesis-Intersection/yolo/run/baseline/yolo11s/yolo11s-16/weights/best.pt"
TEST_IMAGES_PATH = "/home/ubuntu/thesis-Intersection/yolo/data/test/images"
OUTPUT_DIR = "/home/ubuntu/thesis-Intersection/yolo/run/predictions"

# Create output directory if it doesn't exist
os.makedirs(OUTPUT_DIR, exist_ok=True)

def run_predictions():
    """
    Run YOLO predictions on test images following Ultralytics documentation
    """
    print("Loading trained YOLO model...")
    model = YOLO(MODEL_PATH)

    print(f"Running predictions on images from: {TEST_IMAGES_PATH}")
    print(f"Saving results to: {OUTPUT_DIR}")

    # Run predictions with optimized settings for report generation
    results = model.predict(
        source=TEST_IMAGES_PATH,  # Directory containing test images
        # conf=0.25,                # Confidence threshold
        # iou=0.7,                 # IoU threshold for NMS
        save=True,                # Save prediction results
        save_txt=True,            # Save predictions as .txt files
        save_conf=True,           # Save confidence scores in .txt files
        save_crop=False,          # Don't crop detected objects (can be enabled if needed)
        show_labels=True,         # Show class labels on predictions
        show_conf=True,           # Show confidence scores on predictions
        line_width=2,             # Bounding box line width
        project=OUTPUT_DIR,       # Output directory
        name="test_predictions",  # Subdirectory name
        exist_ok=True,            # Overwrite existing results
        verbose=True              # Verbose output
    )

    print(f"\nPredictions completed! Results saved to: {OUTPUT_DIR}/test_predictions")

    # Generate summary report
    generate_summary_report(results)

    return results

def generate_summary_report(results):
    """
    Generate a summary report of the predictions
    """
    total_images = len(results)
    total_detections = sum(len(result.boxes) for result in results)

    print("\n=== PREDICTION SUMMARY REPORT ===")
    print(f"Total images processed: {total_images}")
    print(f"Total detections: {total_detections}")
    print(f"Average detections per image: {total_detections/total_images:.2f}")

    # Count detections per class
    class_counts = {"roundabout": 0, "intersection": 0}
    for result in results:
        if result.boxes is not None:
            for box in result.boxes:
                class_id = int(box.cls.item())
                class_name = "roundabout" if class_id == 0 else "intersection"
                class_counts[class_name] += 1

    print("\nDetections per class:")
    for class_name, count in class_counts.items():
        print(f"  {class_name}: {count}")

    # Save detailed results to file
    report_path = os.path.join(OUTPUT_DIR, "prediction_report.txt")
    with open(report_path, "w") as f:
        f.write("YOLO Prediction Report\n")
        f.write("=====================\n\n")
        f.write(f"Model: {MODEL_PATH}\n")
        f.write(f"Test Images: {TEST_IMAGES_PATH}\n")
        f.write(f"Total Images: {total_images}\n")
        f.write(f"Total Detections: {total_detections}\n")
        f.write(".2f")
        f.write("\n\nDetections per class:\n")
        for class_name, count in class_counts.items():
            f.write(f"  {class_name}: {count}\n")

        f.write("\n\nPer-image breakdown:\n")
        for i, result in enumerate(results):
            image_name = Path(result.path).name
            detections = len(result.boxes) if result.boxes is not None else 0
            f.write(f"  {image_name}: {detections} detections\n")

    print(f"\nDetailed report saved to: {report_path}")

if __name__ == "__main__":
    try:
        # Set environment variables for better CUDA performance
        os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
        os.environ['TORCH_USE_CUDA_DSA'] = '1'

        # Run predictions
        results = run_predictions()

        print("\n✅ Prediction process completed successfully!")
        print(f"📁 Check the results in: {OUTPUT_DIR}/test_predictions")
        print("   - Images with bounding boxes: *.jpg files")
        print("   - Prediction labels: *.txt files")
        print("   - Summary report: prediction_report.txt")

    except Exception as e:
        print(f"❌ Error during prediction: {e}")
        raise
