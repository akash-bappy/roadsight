import os
from collections import defaultdict
import matplotlib.pyplot as plt
import numpy as np
import json

# Base path
base_path = '/home/ubuntu/thesis-Intersection/yolo/data'
json_path = os.path.join(base_path, 'dataset_stats.json')
# Define the data splits
data_splits = ['train', 'val', 'test']

# Class names
class_names = ['roundabout', 'intersection']

# Dictionary to hold counts: subfolder -> class_id -> count
stats = defaultdict(lambda: defaultdict(int))

for split in data_splits:
    labels_path = os.path.join(base_path, split, 'labels')
    if not os.path.exists(labels_path):
        print(f"Labels path {labels_path} does not exist.")
        continue
    
    for filename in os.listdir(labels_path):
        if filename.endswith('.txt'):
            filepath = os.path.join(labels_path, filename)
            with open(filepath, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        class_id = int(float(parts[0]))
                        stats[split][class_id] += 1

# Print the stats
print("Statistics of instances per class for each subfolder:")
print("-" * 50)
for subfolder in data_splits:
    print(f"\n{subfolder.upper()}:")
    total_instances = 0
    for class_id in range(len(class_names)):
        count = stats[subfolder][class_id]
        print(f"  {class_names[class_id]}: {count}")
        total_instances += count
    print(f"  Total: {total_instances}")

# Overall stats
print("\n" + "=" * 50)
print("OVERALL:")
overall = defaultdict(int)
for subfolder in data_splits:
    for class_id in range(len(class_names)):
        overall[class_id] += stats[subfolder][class_id]

for class_id in range(len(class_names)):
    print(f"  {class_names[class_id]}: {overall[class_id]}")
print(f"  Total: {sum(overall.values())}")

# Save stats to JSON file
output_data = {
    "dataset_split_instances": {sub: dict(stats[sub]) for sub in data_splits},
    "overall_dataset_instances": dict(overall),
    "class_names": class_names
}

# Load existing data if file exists, otherwise start with empty dict
try:
    with open(json_path, 'r') as f:
        existing_data = json.load(f)
except FileNotFoundError:
    existing_data = {}

# Update existing data with new output_data
existing_data.update(output_data)

# Write the updated data back to the file
with open(json_path, 'w') as f:
    json.dump(existing_data, f, indent=4)
print(f"\nStats saved to '{json_path}'")

# Plotting the statistics
fig, ax = plt.subplots(figsize=(10, 6))

# Prepare data for plotting
x = np.arange(len(data_splits))  # the label locations
width = 0.35  # the width of the bars

# Get counts for each class
roundabout_counts = [stats[sub][0] for sub in data_splits]
intersection_counts = [stats[sub][1] for sub in data_splits]

# Create bars
rects1 = ax.bar(x - width/2, roundabout_counts, width, label='Roundabout', color='skyblue')
rects2 = ax.bar(x + width/2, intersection_counts, width, label='Intersection', color='lightcoral')

# Add some text for labels, title and custom x-axis tick labels, etc.
ax.set_xlabel('Subfolders')
ax.set_ylabel('Number of Instances')
ax.set_title('Instances per Class for Each Subfolder')
ax.set_xticks(x)
ax.set_xticklabels([s.upper() for s in data_splits])
ax.legend()

# Add value labels on bars
def autolabel(rects):
    for rect in rects:
        height = rect.get_height()
        ax.annotate('{}'.format(height),
                    xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 3),  # 3 points vertical offset
                    textcoords="offset points",
                    ha='center', va='bottom')

autolabel(rects1)
autolabel(rects2)

fig.tight_layout()

# Save the plot
plt.savefig('/home/ubuntu/thesis-Intersection/yolo/data/instance_stats_plot.png')
print("\nPlot saved as 'instance_stats_plot.png'")

# Show the plot (optional, but since we're in a script, maybe not)
# plt.show()
