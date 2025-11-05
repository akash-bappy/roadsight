import os
import time
import torch
import wandb
from ultralytics import YOLO
from ultralytics.engine.trainer import BaseTrainer
 
# Sweep configuration
sweep_config = {
    "method": "bayes",
    "metric": {"name": "metrics/mAP50(B)", "goal": "maximize"},
    "parameters": {
        "lr0": {"min": 1e-5, "max": 1e-3, "distribution": "log_uniform_values"},
        "lrf": {"min": 1e-5, "max": 1e-1, "distribution": "log_uniform_values"},
        "momentum": {"min": 0.6, "max": 0.98},
        "weight_decay": {"min": 1e-5, "max": 1e-2, "distribution": "log_uniform_values"},
        "warmup_momentum": {"min": 0.6, "max": 0.98},
        "hsv_h": {"min": 0.0, "max": 0.9},
        "hsv_s": {"min": 0.0, "max": 0.9},
        "hsv_v": {"min": 0.0, "max": 0.9},
        "degrees": {"min": 0.0, "max": 60.0},
        "translate": {"min": 0.0, "max": 0.9},
        "scale": {"min": 0.0, "max": 0.9},
        "shear": {"min": 0.0, "max": 60.0},
        "perspective": {"min": 0.0, "max": 0.001},
        "flipud": {"min": 0.0, "max": 1.0},
        "fliplr": {"min": 0.0, "max": 1.0},
        "mosaic": {"min": 0.0, "max": 1.0},
        "mixup": {"min": 0.0, "max": 1.0},
        "copy_paste": {"min": 0.0, "max": 1.0},
        "auto_augment": {"values": ["randaugment", "augmix", "autoaugment", "cutout", "gridmask", "mosaic"]},
        "erasing": {"min": 0.0, "max": 1.0},
        "crop_fraction": {"min": 0.0, "max": 1.0},
        "dropout": {"min": 0.0, "max": 0.5},
        "bgr": {"min": 0.0, "max": 1.0},
        "batch": {"values": [4, 8, 16, 32, 64]},
        "box": {"min": 0.01, "max": 0.9},
        "cls": {"min": 0.2, "max": 2.0},
        "dfl": {"min": 0.4, "max": 1.6},
    },
    "early_terminate": {"type": "hyperband", "min_iter": 5},
}
 
# Callback function to log metrics per epoch
def log_epoch_metrics(trainer: BaseTrainer):
    train_metrics = {
        "epoch": trainer.epoch + 1,
        "train/box_loss": trainer.loss_items[0].item(),
        "train/cls_loss": trainer.loss_items[1].item(),
        "train/dfl_loss": trainer.loss_items[2].item(),
    }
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
 
    # Use the WandB run ID for consistent naming
    run_name = f"sweep-{wandb.run.id}"
    wandb.run.name = run_name  # Set WandB run name to match
    save_dir = './run/tune-v11m'
    run_dir = os.path.join(save_dir, run_name)
 
    model = YOLO('yolov11m.pt')
    model.add_callback("on_train_epoch_end", log_epoch_metrics)
 
    try:
        start_time = time.time()
        results = model.train(
            data="/home/akash/thesis-Intersection/yolo/data/data.yaml",
            epochs=20,
            patience=5,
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
            "epochs_intended": 20,
            "training_time_s": training_time_s,
            "lr0": config.lr0,
            "batch": config.batch,
            "box": config.box,
            "cls": config.cls,
            "dfl": config.dfl,
        }
 
        # Log confusion matrix with error handling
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
 
    except Exception as e:
        wandb.log({"error": str(e)})
        raise e
    finally:
        wandb.finish()
 
# Run the sweep
sweep_id = wandb.sweep(sweep_config, project="YOLOv11-WandB-Sweep")
wandb.agent(sweep_id, function=train, count=2)