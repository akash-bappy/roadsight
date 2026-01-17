import os
from ultralytics import YOLO

# Set environment variables
os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'

# Configuration
model_name = 'yolo11s'
data_config = os.path.abspath('data/data.yaml')
project_dir = 'run/train_final'
run_name = f'{model_name}_tuned_final'

# Best Hyperparameters from Ray Tune (Trial 81bd7_00044)
hyperparameters = {
    'lr0': 0.03925513748957007,
    'lrf': 0.0190442771882134,
    'momentum': 0.9010270639661162,
    'weight_decay': 0.0008922365845121184,
    'warmup_epochs': 1.450611921336566,
    'warmup_momentum': 0.7203481254397256,
    'dropout': 0.0773801260295975,
    'box': 8.314398412791391,
    'cls': 1.449440480613461,
    'dfl': 1.4416277696857196,
}

print("="*80)
print(f"STARTING FINAL TRAINING: {model_name}")
print(f"Data: {data_config}")
print(f"Hyperparameters: {hyperparameters}")
print("="*80)

# Load model
model = YOLO(f'{model_name}.pt')

# Train
results = model.train(
    data=data_config,
    epochs=100,            # Train for longer
    imgsz=640,
    device=0,
    project=project_dir,
    name=run_name,
    exist_ok=True,
    batch=16,              # Adjust based on GPU memory
    patience=20,           # Early stopping
    save=True,
    
    # Tuned Hyperparameters
    **hyperparameters
)

print(f"\n✅ Training completed. Results saved to {project_dir}/{run_name}")

# Validation
print("\nRunning Validation...")
metrics = model.val(data=data_config)
print(metrics.box.map)
