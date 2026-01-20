# WandB Bayesian Sweep Fix

## Problem Identified

The Bayesian optimization algorithm was **NOT working correctly** due to a critical metric logging issue:

### Root Cause
WandB's sweep controller couldn't see the `metrics/mAP50-95(B)` metric because:
1. Ultralytics YOLO logs metrics internally to CSV files
2. These metrics were **NOT automatically forwarded to WandB**
3. The sweep controller optimized based on incomplete/missing data
4. Result: Bayesian optimization degraded to random sampling after ~23 runs

### Evidence
- Run 3 (ethereal-sweep-3): 2.26% mAP → marked as "best"
- Run 45 (woven-sweep-45): 14.57% mAP → not recognized as better
- Gaussian Process warnings starting at run 23: "kernel close to bounds"
- `predicted_value` always negative, indicating metric inversion/absence

## Solution Implemented

### Fix #1: Added Callback to Log Metrics
```python
def log_final_metrics(trainer):
    """Log final validation metrics to WandB for sweep optimization"""
    if hasattr(trainer, 'metrics') and trainer.metrics:
        final_map50_95 = trainer.metrics.get('metrics/mAP50-95(B)', 0.0)
        final_map50 = trainer.metrics.get('metrics/mAP50(B)', 0.0)
        final_precision = trainer.metrics.get('metrics/precision(B)', 0.0)
        final_recall = trainer.metrics.get('metrics/recall(B)', 0.0)
        
        wandb.log({
            'metrics/mAP50-95(B)': final_map50_95,
            'metrics/mAP50(B)': final_map50,
            'metrics/precision(B)': final_precision,
            'metrics/recall(B)': final_recall,
        })

# Register callback with model
model.add_callback("on_train_end", log_final_metrics)
```

### Fix #2: Backup CSV Reader
Added fallback to read metrics from `results.csv` if callback fails:
```python
# Read from CSV file as last resort
csv_path = os.path.join(run_dir, 'results.csv')
if os.path.exists(csv_path):
    df = pd.read_csv(csv_path)
    last_row = df.iloc[-1]
    final_metrics = {
        'metrics/mAP50-95(B)': last_row.get('metrics/mAP50-95(B)', 0.0),
        # ... other metrics
    }
    wandb.log(final_metrics)
```

## Testing

Run the test script before starting a new sweep:
```bash
python test_wandb_metric.py
```

This will:
1. Train for 3 epochs (quick test)
2. Verify callback logs metrics to WandB
3. Display WandB dashboard URL to verify metrics appear

**Expected output:**
```
✓ Logged final metrics to WandB: mAP50-95=0.xxxxx
```

Check WandB dashboard and confirm `metrics/mAP50-95(B)` appears in run summary.

## Next Steps

### Option 1: Run New Clean Sweep (Recommended)
```bash
python tune_wandb.py
```

**Why?** Previous 50 runs were essentially random samples. A new sweep with proper metric logging will:
- Actually use Bayesian optimization
- Converge faster to optimal hyperparameters
- Show increasing `predicted_value` and `success_probability`
- No "kernel bounds" warnings

### Option 2: Extract Best Config from Previous Sweep
If you want to use the accidentally-good configuration from run 45:

```bash
# View best config
cat run/tune/yolo11s-tune-woven-sweep-45/args.yaml

# Key parameters:
# - batch: 16
# - lr0: 0.01868 (approx)
# - box: 6.97
# - cls: 0.605
# - dfl: 1.31
# - momentum: 0.902
```

Train with these parameters for 100 epochs:
```bash
# Update train-final.py with these values
python train-final.py
```

## What Changed in tune_wandb.py

### Before (Broken)
```python
results = model.train(...)
# Metrics logged internally but NOT to WandB
wandb.finish()  # ← WandB sweep sees no metric!
```

### After (Fixed)
```python
model.add_callback("on_train_end", log_final_metrics)  # ← NEW
results = model.train(...)
# Callback logs metrics to WandB during training
# Backup CSV reader logs metrics after training
wandb.finish()  # ← WandB now has the metric!
```

## Monitoring Future Sweeps

When running a new sweep, watch for these signs it's working:

### Good Signs ✅
```
predicted_value: 0.05 → 0.08 → 0.12  (increasing)
success_probability: 0.15 → 0.45 → 0.67  (increasing)
expected_improvement: stable values
warnings: (none)
```

### Bad Signs ❌
```
predicted_value: -0.02 → -0.05 → -0.08  (negative/decreasing)
success_probability: always < 0.20
warnings: "kernel close to bounds"
```

## References

- [Ultralytics Callbacks Documentation](https://docs.ultralytics.com/usage/callbacks/)
- [WandB Sweeps Documentation](https://docs.wandb.ai/guides/sweeps)
- Fixed file: `/home/ubuntu/thesis-Intersection/roadsight/tune_wandb.py`
- Test script: `/home/ubuntu/thesis-Intersection/roadsight/test_wandb_metric.py`
