#!/usr/bin/env python3
"""
Merge and average k-fold cross-validation results from YOLO training.
Combines results from 5 folds and computes averages for each epoch.
"""

import csv
import os
from pathlib import Path

def merge_kfold_results(kfold_dir):
    """
    Merge results from 5 k-fold splits and compute averages.

    Args:
        kfold_dir (str): Path to the kfold directory containing fold results

    Returns:
        list: List of dictionaries with averaged results
    """
    kfold_path = Path(kfold_dir)

    # Find all fold directories
    fold_dirs = [d for d in kfold_path.iterdir() if d.is_dir() and d.name.startswith('yolo11s-fold-')]
    fold_dirs.sort()  # Ensure consistent ordering

    print(f"Found {len(fold_dirs)} fold directories:")
    for fold_dir in fold_dirs:
        print(f"  - {fold_dir.name}")

    if len(fold_dirs) != 5:
        raise ValueError(f"Expected 5 fold directories, found {len(fold_dirs)}")

    # Read results from each fold
    fold_data = []
    headers = None

    for fold_dir in fold_dirs:
        results_file = fold_dir / "results.csv"
        if not results_file.exists():
            raise FileNotFoundError(f"Results file not found: {results_file}")

        with open(results_file, 'r') as f:
            reader = csv.DictReader(f)
            if headers is None:
                headers = reader.fieldnames
            data = list(reader)

        fold_data.append(data)
        print(f"Loaded {len(data)} epochs from {fold_dir.name}")

    # Verify all folds have the same number of epochs
    epoch_counts = [len(data) for data in fold_data]
    if len(set(epoch_counts)) != 1:
        raise ValueError(f"Folds have different numbers of epochs: {epoch_counts}")

    # Average results across folds
    num_epochs = len(fold_data[0])
    averaged_results = []

    # Columns to average (exclude epoch and time columns)
    numeric_columns = [col for col in headers if col not in ['epoch', 'time']]

    print(f"Averaging {len(numeric_columns)} numeric columns across {len(fold_data)} folds...")

    for epoch_idx in range(num_epochs):
        epoch_result = {}

        # Copy epoch number
        epoch_result['epoch'] = fold_data[0][epoch_idx]['epoch']

        # Average time
        times = [float(data[epoch_idx]['time']) for data in fold_data]
        epoch_result['time'] = sum(times) / len(times)

        # Average numeric columns
        for col in numeric_columns:
            values = [float(data[epoch_idx][col]) for data in fold_data]
            epoch_result[col] = sum(values) / len(values)

        averaged_results.append(epoch_result)

    return averaged_results, headers

def main():
    # Path to kfold results directory
    kfold_dir = "/home/ubuntu/thesis-Intersection/yolo/run/kfold"
    output_file = "/home/ubuntu/thesis-Intersection/yolo/run/kfold/kv_result.csv"

    print("Merging k-fold cross-validation results...")
    print(f"Input directory: {kfold_dir}")
    print(f"Output file: {output_file}")
    print()

    try:
        # Merge and average results
        averaged_results, headers = merge_kfold_results(kfold_dir)

        # Save to CSV
        with open(output_file, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=headers)
            writer.writeheader()
            writer.writerows(averaged_results)

        print("\n✅ Successfully merged and averaged k-fold results!")
        print(f"Results saved to: {output_file}")
        print(f"Total epochs: {len(averaged_results)}")
        print(f"Columns: {headers}")

        # Show final metrics summary
        final_epoch = averaged_results[-1]
        print("\n📊 Final averaged metrics (epoch 100):")
        print(f"  Precision: {final_epoch['metrics/precision(B)']:.4f}")
        print(f"  Recall: {final_epoch['metrics/recall(B)']:.4f}")
        print(f"  mAP50: {final_epoch['metrics/mAP50(B)']:.4f}")
        print(f"  mAP50-95: {final_epoch['metrics/mAP50-95(B)']:.4f}")

    except Exception as e:
        print(f"❌ Error: {e}")
        return 1

    return 0

if __name__ == "__main__":
    exit(main())