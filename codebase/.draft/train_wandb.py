from ultralytics import YOLO
# Load a COCO-pretrained YOLOv8n model

model = YOLO('yolov8x.pt')

# Display model information (optional)
model.info()

# Train the model on the COCO8 example dataset for 100 epochs
results = model.train(data= r"/home/akash/thesis-Intersection/yolo/data/data.yaml", epochs=1000,patience =500, device = 'cuda', batch=16, project="wandb", name="yolov8x")

