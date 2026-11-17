from ultralytics import YOLO

# Load a pretrained YOLO11n model
model = YOLO("/home/ubuntu/thesis-Intersection/yolo/log-final/yolo11m.pt-best-32/weights/best.pt")

# Define path to directory containing images and videos for inference
source = "/home/ubuntu/lidar/data_may_18/image"

# Run inference on the source
results = model(source, save=True, agnostic_nms=True, conf=0.25)  # generator of Results objects