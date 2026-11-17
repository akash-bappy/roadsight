import os
import time
import torch
import wandb
from ultralytics import YOLO
from ultralytics.engine.trainer import BaseTrainer

# Sweep configuration with refined ranges
sweep_config = {
    "method": "bayes",
    "metric": {"name": "metrics/mAP50-95(B)", "goal": "maximize"},  # Changed to mAP50-95(B)
    "parameters": {
        "lr0": {"min": 1e-4, "max": 1e-2, "distribution": "log_uniform_values"},
        "lrf": {"min": 1e-4, "max": 1e-2, "distribution": "log_uniform_values"},
        "momentum": {"min": 0.8, "max": 0.95},
        "weight_decay": {"min": 1e-5, "max": 5e-4, "distribution": "log_uniform_values"},
        "warmup_momentum": {"min": 0.8, "max": 0.95},
        "hsv_h": {"min": 0.0, "max": 0.1},
        "hsv_s": {"min": 0.0, "max": 0.7},
        "hsv_v": {"min": 0.0, "max": 0.7},
        "degrees": {"min": 0.0, "max": 15.0},
        "translate": {"min": 0.0, "max": 0.2},
        "scale": {"min": 0.2, "max": 0.8},
        "shear": {"min": 0.0, "max": 10.0},
        "perspective": {"min": 0.0, "max": 0.0005},
        "flipud": {"min": 0.0, "max": 0.5},
        "fliplr": {"min": 0.0, "max": 0.5},
        "mosaic": {"min": 0.0, "max": 0.8},
        "mixup": {"min": 0.0, "max": 0.2},
        "copy_paste": {"min": 0.0, "max": 0.2},
        "auto_augment": {"values": ["randaugment", "autoaugment", "mosaic"]},
        "erasing": {"min": 0.0, "max": 0.4},
        "crop_fraction": {"min": 0.7, "max": 1.0},
        "dropout": {"min": 0.0, "max": 0.3},
        "bgr": {"min": 0.0, "max": 0.2},
        "batch": {"values": [4, 8, 16, 32]},
        "box": {"min": 0.05, "max": 0.5},
        "cls": {"min": 0.3, "max": 1.5},
        "dfl": {"min": 0.5, "max": 1.5},
    },
    "early_terminate": {"type": "hyperband", "min_iter": 10},
}

# Callback to log metrics and check for instability
def log_epoch_metrics(trainer: BaseTrainer):
    train_metrics = {
        "epoch": trainer.epoch + 1,
        "train/box_loss": trainer.loss_items[0].item(),
        "train/cls_loss": trainer.loss_items[1].item(),
        "train/dfl_loss": trainer.loss_items[2].item(),
    }
    
    # Check for NaN losses
    if any(torch.isnan(torch.tensor(loss)) for loss in train_metrics.values()):
        print(f"NaN loss detected at epoch {trainer.epoch + 1}. Terminating run.")
        trainer.stop_training = True
        wandb.log({"error": "NaN loss detected"})
        return

    wandb.log(train_metrics)

    if trainer.validator and hasattr(trainer, 'metrics'):
        val_metrics = {
            "val/box_loss": trainer.metrics.get("val/box_loss", 0),
            "val/cls_loss": trainer.metrics.get("val/cls_loss", 0),
            "val/dfl_loss": trainer.metrics.get("val/dfl_loss", 0),
            "metrics/mAP50(B)": trainer.metrics.get("metrics/mAP50(B)", 0),
            "metrics/mAP50-95(B)": trainer.metrics.get("metrics/mAP50-95(B)", 0),
            "metrics/precision(B)": trainer.metrics.get("metrics/precision(B)", 0),
            "metrics/recall(B)": trainer.metrics.get("metrics/recall(B)", 0),
        }
        wandb.log(val_metrics)

# Training function
def train():
    run = wandb.init(config=sweep_config)
    config = wandb.config

    # Use WandB run ID for consistent naming
    run_name = f"sweep-{wandb.run.id}"
    wandb.run.name = run_name
    save_dir = './run/tune-v11m'
    run_dir = os.path.join(save_dir, run_name)

    # Check GPU memory availability
    if torch.cuda.is_available():
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1e9  # GB
        if config.batch * 0.1 > gpu_memory:
            print(f"Warning: Batch size {config.batch} may exceed GPU memory ({gpu_memory:.2f} GB)")
            wandb.log({"warning": f"High batch size: {config.batch} for {gpu_memory:.2f} GB GPU"})
            config.batch = min(config.batch, 16)

    model = YOLO('yolov11m.pt')
    model.add_callback("on_train_epoch_end", log_epoch_metrics)

    try:
        start_time = time.time()
        results = model.train(
            data="/home/ubuntu/thesis-Intersection/yolo/data/data.yaml",
            epochs=100,  # Increased to 100
            patience=10,
            batch=config.batch,
            device='cuda' if torch.cuda.is_available() else 'cpu',
            project=run_dir,
            name=run_name,
            augment=True,
            plots=True,
            save=True,
            lr0=config.lr0,
            lrf=config.lrf,
            momentum=config.momentum,
            weight_decay=config.weight_decay,
            warmup_momentum=config.warmup_momentum,
            hsv_h=config.hsv_h,
            hsv_s=config.hsv_s,
            hsv_v=config.hsv_v,
            degrees=config.degrees,
            translate=config.translate,
            scale=config.scale,
            shear=config.shear,
            perspective=config.perspective,
            flipud=config.flipud,
            fliplr=config.fliplr,
            mosaic=config.mosaic,
            mixup=config.mixup,
            copy_paste=config.copy_paste,
            auto_augment=config.auto_augment,
            erasing=config.erasing,
            crop_fraction=config.crop_fraction,
            dropout=config.dropout,
            bgr=config.bgr,
            box=config.box,
            cls=config.cls,
            dfl=config.dfl,
        )
        training_time_s = time.time() - start_time

        # Final logging
        log_dict = {
            "metrics/mAP50(B)": results.results_dict["metrics/mAP50(B)"],
            "metrics/mAP50-95(B)": results.results_dict["metrics/mAP50-95(B)"],
            "metrics/precision(B)": results.results_dict["metrics/precision(B)"],
            "metrics/recall(B)": results.results_dict["metrics/recall(B)"],
            "fitness": results.fitness,
            "training_time_s": training_time_s,
        }

        # Log confusion matrix
        confusion_matrix_path = os.path.join(run_dir, "confusion_matrix.png")
        try:
            results.confusion_matrix.plot(save_dir=run_dir, normalize=False)
            if os.path.exists(confusion_matrix_path):
                log_dict["confusion_matrix"] = wandb.Image(confusion_matrix_path)
            else:
                print(f"Warning: Confusion matrix not found at {confusion_matrix_path}")
        except Exception as e:
            print(f"Failed to save/log confusion matrix: {e}")

        wandb.log(log_dict)

    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            print(f"GPU out of memory with batch size {config.batch}. Try reducing batch size.")
            wandb.log({"error": "GPU out of memory", "batch": config.batch})
        else:
            wandb.log({"error": str(e)})
        raise e
    except Exception as e:
        wandb.log({"error": str(e)})
        raise e
    finally:
        wandb.finish()

# Run the sweep with 200 variations
sweep_id = wandb.sweep(sweep_config, project="YOLOv11-WandB-Sweep")
wandb.agent(sweep_id, function=train, count=200)  # Increased to 200 runs
