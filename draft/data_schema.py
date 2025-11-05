import os

base_dir = "/home/ubuntu/thesis-Intersection/yolo/data"

def count_files(directory, ext=None):
    """Counts files with a given extension in a directory and its subdirectories."""
    count = 0
    for root, _, files in os.walk(directory):
        if ext:
            count += len([f for f in files if f.endswith(ext)])
        else:
            count += len(files)
    return count

def print_tree(directory, indent=""):
    """Recursively prints the directory structure with file counts."""
    # Replaced full tree output with a concise schema-style summary
    def _count_top_level(d):
        try:
            return count_files(d)
        except Exception:
            return 0

    print(f"Schema for: {directory}")
    try:
        items = sorted(os.listdir(directory))
    except FileNotFoundError:
        print(f"  (directory not found: {directory})")
        return

    for item in items:
        path = os.path.join(directory, item)
        if os.path.isdir(path):
            total = _count_top_level(path)
            print(f"- {item}/ ({total} files)")
            # show immediate children counts (useful for train/val/test and images/labels)
            try:
                subs = sorted(os.listdir(path))
            except Exception:
                subs = []
            for sub in subs:
                subpath = os.path.join(path, sub)
                if os.path.isdir(subpath):
                    subcount = _count_top_level(subpath)
                    print(f"    └─ {sub}/ ({subcount} files)")
        else:
            print(f"- {item}")

def count_annotated_images(images_dir, labels_dir=None):
    """Count images that have corresponding annotation files.

    If `labels_dir` is provided, this function will look for annotation files in
    the labels directory using the mirrored relative path from `images_dir`.
    If `labels_dir` is not provided, it will look for .txt files next to images.
    """
    annotated_count = 0
    for root, _, files in os.walk(images_dir):
        for file in files:
            if file.lower().endswith((".jpg", ".png")):
                # Build the expected label filename
                label_file = os.path.splitext(file)[0] + ".txt"

                if labels_dir:
                    # Compute relative directory from images_dir to preserve subdirectory structure
                    rel_dir = os.path.relpath(root, images_dir)
                    if rel_dir == ".":
                        rel_dir = ""
                    label_path = os.path.join(labels_dir, rel_dir, label_file) if rel_dir else os.path.join(labels_dir, label_file)
                else:
                    # Labels stored next to images
                    label_path = os.path.join(root, label_file)

                if os.path.exists(label_path):
                    annotated_count += 1
    return annotated_count


def count_unannotated_images(images_dir, labels_dir=None):
    """Count images that do not have corresponding annotation files."""
    # Use the annotated counter to compute unannotated images robustly
    total_images = count_files(images_dir, ".jpg") + count_files(images_dir, ".png")
    annotated = count_annotated_images(images_dir, labels_dir)
    return total_images - annotated

def analyze_set(set_name, images_dir, labels_dir):
    """Analyze a specific dataset set (train/val/test)"""
    if os.path.exists(images_dir) and os.path.exists(labels_dir):
        image_count = count_files(images_dir, ".jpg") + count_files(images_dir, ".png")
        label_count = count_files(labels_dir, ".txt")
        
        # Count annotated images by checking for corresponding .txt files in labels_dir
        annotated_count = count_annotated_images(images_dir, labels_dir)
        
        print(f"\n{set_name} set analysis:")
        print(f"  Images: {image_count}")
        print(f"  Labels: {label_count}")
        print(f"  Annotated images: {annotated_count}")
        print(f"  Unannotated images: {image_count - annotated_count}")

def main():
    global base_dir
    base_file_count = count_files(base_dir)

    print(f"Data ({base_file_count} files):")
    print_tree(base_dir)

    # Analyze each dataset set
    analyze_set("Train", 
                os.path.join(base_dir, "train", "images"), 
                os.path.join(base_dir, "train", "labels"))
    
    analyze_set("Validation", 
                os.path.join(base_dir, "val", "images"), 
                os.path.join(base_dir, "val", "labels"))
    
    analyze_set("Test", 
                os.path.join(base_dir, "test", "images"), 
                os.path.join(base_dir, "test", "labels"))

    print("\nOverall statistics:")
    # For overall stats, we need to count all images and their annotations across the entire dataset
    total_images = count_files(os.path.join(base_dir, "train", "images")) + \
                   count_files(os.path.join(base_dir, "val", "images")) + \
                   count_files(os.path.join(base_dir, "test", "images"))
    
    total_annotated = count_annotated_images(os.path.join(base_dir, "train", "images"), os.path.join(base_dir, "train", "labels")) + \
                     count_annotated_images(os.path.join(base_dir, "val", "images"), os.path.join(base_dir, "val", "labels")) + \
                     count_annotated_images(os.path.join(base_dir, "test", "images"), os.path.join(base_dir, "test", "labels"))
    
    print("Image with annotations:", total_annotated)
    print("Background without annotations:", total_images - total_annotated)

if __name__ == "__main__":
    main()
