from ultralytics import YOLO

# NOTE: This is a legacy/draft file. For current training, see:
# - train.py (baseline training)
# - tune_wandb.py (WandB sweep tuning)
# - tune_ray.py (Ray Tune optimization)

# Load a COCO-pretrained YOLO11 model
model = YOLO('yolo11s.pt')

# Display model information (optional)
model.info()

# Train the model
results = model.train(
    data="/home/ubuntu/thesis-Intersection/roadsight/data/data.yaml",
    epochs=100,
    patience=15,
    device='cuda',
    batch=16,
    project="draft-experiments",
    name="yolo11s-draft-test"
)

