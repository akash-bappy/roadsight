import os
import sys
from ultralytics import YOLO
# import logging
import wandb


# Load the COCO-pretrained YOLOv8 model
model = YOLO('yolo11m.pt')  ### CHANGE THIS if needed

# Batch size for training
batch_size = 16 ### CHANGE THIS if needed

# Set WANDB_DIR to save the logs in the 'results' folder
os.environ['WANDB_DIR'] = './results'

# Set the directory where you want to save logs and results
save_dir = './results'

# Create a subdirectory with a name based on the model and batch size
run_name = f"{model.model_name}-tune-{batch_size}"
run_dir = os.path.join(save_dir, run_name)


results = model.train(
    data=r"/home/akash/thesis-Intersection/yolo/data/data.yaml",  # Path to your dataset YAML file
    epochs=100,  # Number of epochs to train for
    patience=20,  # Number of epochs with no improvement before stopping early
    device='cuda',  # Use CUDA if available
    batch=batch_size,  # Batch size for training
    project="results",  # Weights and Biases project name
    name=f"{model.model_name}-tune-{batch_size}",  # Run name for Weights and Biases
    save_dir=run_dir,  # Save to the `run_name` folder
    augment=True,  #   data augmentation (set to True if you want to enable augmentation)
    use_ray=True,
    iterations=10,

)



