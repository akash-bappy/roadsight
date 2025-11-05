import os
import numpy as np
import matplotlib.pyplot as plt

def analyze_bounding_boxes(labels_dir):
    """Analyze bounding box statistics from YOLO format labels."""
    all_widths = []
    all_heights = []
    all_areas = []
    all_aspect_ratios = []
    class_counts = {0: 0, 1: 0}  # roundabout: 0, intersection: 1
    
    total_boxes = 0
    
    for filename in os.listdir(labels_dir):
        if filename.endswith('.txt'):
            filepath = os.path.join(labels_dir, filename)
            with open(filepath, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        class_id = int(float(parts[0]))
                        x_center = float(parts[1])
                        y_center = float(parts[2])
                        width = float(parts[3])
                        height = float(parts[4])
                        
                        all_widths.append(width)
                        all_heights.append(height)
                        all_areas.append(width * height)
                        all_aspect_ratios.append(width / height if height > 0 else 1.0)
                        
                        class_counts[class_id] += 1
                        total_boxes += 1
    
    return {
        'widths': all_widths,
        'heights': all_heights,
        'areas': all_areas,
        'aspect_ratios': all_aspect_ratios,
        'class_counts': class_counts,
        'total_boxes': total_boxes
    }

# Analyze all splits
base_path = '/home/ubuntu/thesis-Intersection/yolo/data'
splits = ['train', 'val', 'test']

all_stats = {}
for split in splits:
    labels_path = os.path.join(base_path, split, 'labels')
    if os.path.exists(labels_path):
        stats = analyze_bounding_boxes(labels_path)
        all_stats[split] = stats

# Combine all splits for overall statistics
combined_widths = []
combined_heights = []
combined_areas = []
combined_aspect_ratios = []
total_class_counts = {0: 0, 1: 0}

for split_stats in all_stats.values():
    combined_widths.extend(split_stats['widths'])
    combined_heights.extend(split_stats['heights'])
    combined_areas.extend(split_stats['areas'])
    combined_aspect_ratios.extend(split_stats['aspect_ratios'])
    for class_id in total_class_counts:
        total_class_counts[class_id] += split_stats['class_counts'][class_id]

# Calculate statistics
def calc_stats(data):
    return {
        'mean': np.mean(data),
        'std': np.std(data),
        'min': np.min(data),
        'max': np.max(data),
        'median': np.median(data)
    }

width_stats = calc_stats(combined_widths)
height_stats = calc_stats(combined_heights)
area_stats = calc_stats(combined_areas)
aspect_ratio_stats = calc_stats(combined_aspect_ratios)

print("=== DATASET STATISTICS ===")
print(f"Total bounding boxes: {len(combined_widths)}")
print(f"Class distribution:")
print(f"  Roundabout (0): {total_class_counts[0]} ({total_class_counts[0]/len(combined_widths)*100:.1f}%)")
print(f"  Intersection (1): {total_class_counts[1]} ({total_class_counts[1]/len(combined_widths)*100:.1f}%)")

print(f"\nBounding Box Width (normalized):")
print(f"  Mean: {width_stats['mean']:.3f} ± {width_stats['std']:.3f}")
print(f"  Range: {width_stats['min']:.3f} - {width_stats['max']:.3f}")
print(f"  Median: {width_stats['median']:.3f}")

print(f"\nBounding Box Height (normalized):")
print(f"  Mean: {height_stats['mean']:.3f} ± {height_stats['std']:.3f}")
print(f"  Range: {height_stats['min']:.3f} - {height_stats['max']:.3f}")
print(f"  Median: {height_stats['median']:.3f}")

print(f"\nBounding Box Area (normalized):")
print(f"  Mean: {area_stats['mean']:.3f} ± {area_stats['std']:.3f}")
print(f"  Range: {area_stats['min']:.3f} - {area_stats['max']:.3f}")
print(f"  Median: {area_stats['median']:.3f}")

print(f"\nAspect Ratio (width/height):")
print(f"  Mean: {aspect_ratio_stats['mean']:.3f} ± {aspect_ratio_stats['std']:.3f}")
print(f"  Range: {aspect_ratio_stats['min']:.3f} - {aspect_ratio_stats['max']:.3f}")
print(f"  Median: {aspect_ratio_stats['median']:.3f}")

# Print per-split statistics
print(f"\n=== PER-SPLIT STATISTICS ===")
for split in splits:
    if split in all_stats:
        stats = all_stats[split]
        print(f"\n{split.upper()} set:")
        print(f"  Total boxes: {stats['total_boxes']}")
        print(f"  Roundabout: {stats['class_counts'][0]}")
        print(f"  Intersection: {stats['class_counts'][1]}")
        if stats['aspect_ratios']:
            split_ar_stats = calc_stats(stats['aspect_ratios'])
            print(f"  Avg aspect ratio: {split_ar_stats['mean']:.3f}")
