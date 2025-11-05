#   https://dagshub.com/Ultralytics/ultralytics/src/7fadb46445dec1a4dc9f1905b105095d179293f4/docs/usage/hyperparameter_tuning.md
#   https://docs.ultralytics.com/integrations/ray-tune/#usage

import os
import sys
from ultralytics import YOLO
import wandb
from ray import tune




# Load the COCO-pretrained YOLOv8 model
model = YOLO('yolo11m.pt')  ### CHANGE THIS if needed

# Batch size for training
batch_size = 8 ### CHANGE THIS if needed

# Set WANDB_DIR to save the logs in the 'results' folder
# os.environ['WANDB_DIR'] = './results'

# Set the directory where you want to save logs and results
# save_dir = './results'

# Create a subdirectory with a name based on the model and batch size
# run_name = f"{model.model_name}-aug-{batch_size}"
# run_dir = os.path.join(save_dir, run_name)

result_grid = model.tune(
    data=r"/home/ubuntu/thesis-Intersection/yolo/data/data.yaml", 
    use_ray=True,
    iterations=20,
    epochs=100,  # Number of epochs to train for
    patience=20,  # Number of epochs with no improvement before stopping early
    device='cuda',  # Use CUDA if available
    batch=batch_size,  # Batch size for training
    # project="results",  # Weights and Biases project name
    # name=f"{model.model_name}-tune-{batch_size}",  # Run name for Weights and Biases
    # save_dir=run_dir,  # Save to the `run_name` folder
    augment=True,  #   data augmentation (set to True if you want to enable augmentation)

)



# results = model.train(
#     data=r"/home/akash/thesis-Intersection/yolo/data/data.yaml",  # Path to your dataset YAML file
#     epochs=200,  # Number of epochs to train for
#     patience=50,  # Number of epochs with no improvement before stopping early
#     device='cuda',  # Use CUDA if available
#     batch=batch_size,  # Batch size for training
#     project="results",  # Weights and Biases project name
#     name=f"{model.model_name}-aug-{batch_size}",  # Run name for Weights and Biases
#     save_dir=run_dir,  # Save to the `run_name` folder

#     ### Data Augmentation ###
#     augment=True,  #   data augmentation (set to True if you want to enable augmentation)
#     # # # close_mosaic=0,  #   mosaic augmentation
#     # hsv_h=0.1,  #   HSV augmentation
#     # hsv_s=0.7,
#     # hsv_v=0.5,
#     # degrees=30,  #   random rotation
#     # translate=0.5,  #   translation augmentation
#     # scale=0.5,  #   scaling augmentation
#     # shear=-15,  #   shearing augmentation
#     # perspective=0.01,  #   perspective distortion
#     # flipud=0.5,  #   vertical flip
#     # fliplr=0.5,  #   horizontal flip
#     # bgr=0.5,  #   BGR shift
#     # mosaic=0.5,  #   mosaic augmentation
#     # mixup=0.5,  #   mixup
#     # copy_paste=0.5,  #   copy-paste augmentation
#     # auto_augment='randaugment',  #   auto augmentation
#     # erasing=0.5,  #   random erasing
#     # crop_fraction=0.5,  #   random cropping
# )

