import os
import sys
from ultralytics import YOLO
# import logging
import wandb


# Load the COCO-pretrained YOLOv8 model
model = YOLO('yolo11m.pt')  ### CHANGE THIS if needed

# Batch size for training
batch_size = 32 ### CHANGE THIS if needed

# Set WANDB_DIR to save the logs in the 'results' folder
os.environ['WANDB_DIR'] = './results'

# Set the directory where you want to save logs and results
save_dir = './results'

# Create a subdirectory with a name based on the model and batch size
run_name = f"{model.model_name}-aug-nms-{batch_size}"
run_dir = os.path.join(save_dir, run_name)


results = model.train(
    data=r"/home/akash/thesis-Intersection/yolo/data/data.yaml",  # Path to your dataset YAML file
    epochs=200,  # Number of epochs to train for
    patience=50,  # Number of epochs with no improvement before stopping early
    device='cuda',  # Use CUDA if available
    batch=batch_size,  # Batch size for training
    project="results",  # Weights and Biases project name
    name=run_name,  # Run name for Weights and Biases
    save_dir=run_dir,  # Save to the `run_name` folder
    dropout=0.2,  # dropout probability
    nms= True,

    ### Data Augmentation ###
    augment=True,  #   data augmentation (set to True if you want to enable augmentation)
    # # # close_mosaic=0,  #   mosaic augmentation
    hsv_h=0.1,  #   HSV augmentation
    hsv_s=0.25,
    hsv_v=0.5,
    degrees=25,  #   random rotation
    translate=0.1,  #   translation augmentation
    scale=0.25,  #   scaling augmentation
    shear=-8,  #   shearing augmentation
    # perspective=0.01,  #   perspective distortion
    flipud=0.6,  #   vertical flip
    fliplr=0.6,  #   horizontal flip
    bgr=0.02,  #   BGR shift
    # mosaic=0.5,  #   mosaic augmentation
    mixup=0.5,  #   mixup
    copy_paste=0.3,  #   copy-paste augmentation
    auto_augment='augmix', # 'randaugment', 'autoaugment' 
    erasing=0.3,  #   random erasing
    # crop_fraction=0.5,  #   random cropping
)



