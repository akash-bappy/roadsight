import os
import sys
from ultralytics import YOLO
import logging
import wandb

class StreamToLogger(object):
    """
    Redirects writes to a logger instance.
    """
    def __init__(self, logger, log_level=logging.INFO):
        self.logger = logger
        self.log_level = log_level
        self.linebuf = ''
        self.encoding = 'utf-8'

    def write(self, buf):
        for line in buf.rstrip().splitlines():
            if self.log_level == logging.ERROR:
                self.logger.error(line.rstrip())
            else:
                self.logger.info(line.rstrip())

    def flush(self):
        pass

    def isatty(self):
        return False

# Load the COCO-pretrained YOLOv8 model
model = YOLO('yolo8m.pt')  ### CHANGE THIS if needed

# Batch size for training
batch_size = 8 ### CHANGE THIS if needed

# Set WANDB_DIR to save the logs in the 'results' folder
os.environ['WANDB_DIR'] = './results'

# Set the directory where you want to save logs and results
save_dir = './results'

# Create a subdirectory with a name based on the model and batch size
run_name = f"{model.model_name}-base-{batch_size}"
run_dir = os.path.join(save_dir, run_name)

# Ensure the directory exists
#os.makedirs(run_dir, exist_ok=True)

# Set up logging
log_file = os.path.join(save_dir, f"log_{run_name}.txt")
logger = logging.getLogger()
logger.setLevel(logging.INFO)

# Create file handler which logs even debug messages
fh = logging.FileHandler(log_file)
fh.setLevel(logging.INFO)

# Create console handler with a higher log level
ch = logging.StreamHandler(sys.stdout)
ch.setLevel(logging.INFO)

# Create formatter and add it to the handlers
formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
fh.setFormatter(formatter)
ch.setFormatter(formatter)

# Add the handlers to the logger
logger.addHandler(fh)
logger.addHandler(ch)

# Redirect stdout and stderr to the logger
sys.stdout = StreamToLogger(logger, logging.INFO)
sys.stderr = StreamToLogger(logger, logging.ERROR)

# Train the model and save results to the 'results' folder
logger.info("Starting training...")
results = model.train(
    data=r"/home/akash/thesis-Intersection/yolo/data/data.yaml",  # Path to your dataset YAML file
    epochs=100,  # Number of epochs to train for
    patience=50,  # Number of epochs with no improvement before stopping early
    device='cuda',  # Use CUDA if available
    batch=batch_size,  # Batch size for training
    project="results",  # Weights and Biases project name
    name=f"{model.model_name}-base-{batch_size}",  # Run name for Weights and Biases
    save_dir=run_dir,  # Save to the `run_name` folder

    ### Data Augmentation ###
    augment=True,  # Disable data augmentation (set to True if you want to enable augmentation)
    close_mosaic=0,  # Disable mosaic augmentation
    hsv_h=0.0,  # Disable HSV augmentation
    hsv_s=0.0,
    hsv_v=0.0,
    degrees=0.0,  # Disable random rotation
    translate=0.0,  # Disable translation augmentation
    scale=0.0,  # Disable scaling augmentation
    shear=0.0,  # Disable shearing augmentation
    perspective=0.0,  # Disable perspective distortion
    flipud=0.0,  # Disable vertical flip
    fliplr=0.0,  # Disable horizontal flip
    bgr=0.0,  # Disable BGR shift
    mosaic=0.0,  # Disable mosaic augmentation
    mixup=0.0,  # Disable mixup
    copy_paste=0.0,  # Disable copy-paste augmentation
    auto_augment=False,  # Disable auto augmentation
    erasing=0.0,  # Disable random erasing
    crop_fraction=0.0,  # Disable random cropping
)

logger.info("Training completed.")

# Save the results to the ./save_dir folder
results.save(run_dir)
logger.info(f"Results saved to {run_dir}")

