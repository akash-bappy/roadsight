import os
import sys
from ultralytics import YOLO
import wandb

# Load the COCO-pretrained YOLOv8 model
model = YOLO('yolov8x.pt')

# Set the directory where you want to save logs and results
save_dir = './wandb'

# Create a subdirectory with a name based on the model and batch size
run_name = f"{model.model_name}-best-32"
run_dir = os.path.join(save_dir, run_name)


results = model.train(
    data="/home/ubuntu/thesis-Intersection/yolo/data/data.yaml",
    epochs=60,
    patience=30,
    device='cuda',
    batch=32,
    project="log-final",
    name=run_name,
    save_dir=run_dir,
    dropout=0.08617753623372082,
    nms=True,
    exist_ok=True,
    
    # Adjusted learning parameters for better loss balancing
    lr0=0.001,  # Lower learning rate for stability
    lrf=0.01,   # Higher final LR ratio
    momentum=0.937,
    warmup_momentum=0.8,
    weight_decay=0.0005,

    conf=0.5,     # Confidence threshold for training
    iou=0.45,       # NMS IoU threshold

    
    # Loss balancing - to address high DFL loss
    box=0.07192520591479222,  # From your best run
    cls=0.5653844243723417,   # From your best run
    dfl=1.1746257827262874,   # From your best run

    # Data Augmentation (Best Found from smart-sweep-200)
    augment=True,
    hsv_h=0.3347555039039212,
    hsv_s=0.10640098725321,
    hsv_v=0.1250146804866364,
    degrees=4.850542835510168,
    translate=0.007122112372631895,
    scale=0.853198181408736,
    shear=24.58413596711709,
    flipud=0.046608804251101255,
    fliplr=0.2588203153546219,
    mosaic=0.8664736535081735,
    mixup=0.8627162767905853,
    copy_paste=0.5111034769178816,
    auto_augment="autoaugment"
)

# after training, run validation at higher conf and tighter NMS
results = model.val(
    data="/home/ubuntu/thesis-Intersection/yolo/data/data.yaml",
    conf=0.5,      # only count detections ≥ 50% conf
    iou=0.45       # NMS IoU threshold
)
