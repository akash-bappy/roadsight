from ultralytics import YOLO
# Load a COCO-pretrained YOLOv8n model

model = YOLO('yolo11x.pt')

# Display model information (optional)
model.info()

# Train the model on the COCO8 example dataset for 100 epochs
results = model.train(data= r"/home/akash/thesis-Intersection/yolo/data/data.yaml", epochs=1000, device = 'cuda', batch=16, patience =500)
