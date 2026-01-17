import os
from ray.tune import ExperimentAnalysis

# Path to the experiment directory where results are actually stored
# Based on file listing: run/tune_ray/tune
experiment_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), 'run/tune_ray/tune'))

print(f"Analyzing results from: {experiment_dir}")

try:
    analysis = ExperimentAnalysis(experiment_dir)
    
    # Check available metrics
    print("Available trials:", len(analysis.trials))
    
    # Get best trial based on mAP50-95
    # The metric name in the output shown was "metrics/mAP50-95(B)"
    metric = "metrics/mAP50-95(B)"
    mode = "max"
    
    best_trial = analysis.get_best_trial(metric=metric, mode=mode)
    
    if best_trial:
        best_config = best_trial.config
        best_result = best_trial.last_result
        
        print("\n🏆 BEST TRIAL RESULTS:")
        print("-" * 40)
        print(f"Trial ID: {best_trial.trial_id}")
        print(f"mAP50-95: {best_result.get(metric, 'N/A')}")
        
        print("\n🎯 BEST HYPERPARAMETERS:")
        print("-" * 40)
        # Filter relevant hyperparameters
        tuned_params = ['lr0', 'lrf', 'momentum', 'weight_decay', 'warmup_epochs', 'warmup_momentum',
                       'dropout', 'box', 'cls', 'dfl',
                       'hsv_h', 'hsv_s', 'hsv_v', 'degrees', 'translate', 'scale', 'shear', 
                       'perspective', 'flipud', 'fliplr', 'mosaic', 'mixup']
                       
        for param in tuned_params:
            if param in best_config:
                print(f"{param}: {best_config[param]}")
                
        # Also print all config to be safe
        print("\nFull Config:")
        print(best_config)

    else:
        print("Could not find best trial.")

except Exception as e:
    print(f"Error analyzing results: {e}")
