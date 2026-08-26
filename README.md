# RoadSight: Road Intersection Detection

A comprehensive YOLOv11-based object detection system for identifying and classifying road intersections and roundabouts. This project is part of a thesis on intersection detection using state-of-the-art computer vision techniques.

## 📋 Overview

RoadSight leverages YOLOv11 models to detect and classify two types of road features:
- **Roundabouts**
- **Intersections**

The project includes complete training pipelines, hyperparameter tuning with Weights & Biases (W&B), k-fold cross-validation, and comprehensive evaluation tools.

## 🎯 Features

- **Multi-variant YOLO Training**: Support for YOLOv11n, YOLOv11s, YOLOv11m, YOLOv11l variants
- **K-Fold Cross-Validation**: Robust 5-fold cross-validation for model evaluation
- **Hyperparameter Tuning**: Automated hyperparameter optimization using W&B Sweeps
- **Class Balancing**: Weighted loss calculation for handling class imbalance
- **Comprehensive Visualization**: Tools for dataset analysis and prediction visualization
- **GPU Memory Management**: Optimized training with automatic memory clearing
- **W&B Integration**: Full experiment tracking and visualization

## 📁 Project Structure

```
roadsight/
├── train.py                    # Main training script
├── kfold/                     # K-fold split, training, paired comparison
├── tune.py                    # Hyperparameter tuning with W&B
├── merge_kfold_results.py     # Aggregate k-fold results
├── bench.py                   # Benchmarking script
├── bbox_stats_per_class.py    # Bounding box statistics analysis
├── requirements.txt           # Python dependencies
├── tune.yaml                  # Sweep configuration
├── yolo11n.pt                 # YOLOv11 nano pretrained weights
├── yolo11s.pt                 # YOLOv11 small pretrained weights
├── data/
│   ├── data.yaml              # Dataset configuration
│   ├── train/                 # Training images and labels
│   ├── val/                   # Validation images and labels
│   ├── test/                  # Test images and labels
│   ├── kfold/                 # K-fold split configurations
│   ├── data_split.py          # Dataset splitting utility
│   ├── kfold_create.py        # K-fold split generator
│   ├── annotation_preview.py  # Annotation visualization
│   ├── dataset_preview.py     # Dataset overview
│   └── instance_vis.py        # Instance visualization
├── run/
│   ├── baseline/              # Baseline training results
│   ├── kfold/                 # K-fold training results
│   ├── tune/                  # Hyperparameter tuning results
│   ├── predictions/           # Model predictions
│   └── val/                   # Validation results
└── draft/                     # Experimental scripts and drafts
```

## 🚀 Getting Started

### Prerequisites

- Python 3.8+
- CUDA-capable GPU (recommended: RTX 2080 or better)
- 8GB+ GPU memory

### Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd roadsight
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Set up Weights & Biases:
```bash
wandb login
```

### Dataset Configuration

The dataset is configured in [data/data.yaml](data/data.yaml):
- **Classes**: roundabout, intersection
- **Class weights**: [1.32, 1.0] (balanced for inverse frequency)
- **Splits**: train, val, test

See [data/README.md](data/README.md) for detailed dataset information.

## 🔧 Usage

### Basic Training

Train a single YOLO model variant:

```bash
python train.py
```

Configuration options in [train.py](train.py):
- `yolo_model`: Model architecture (default: 'yolo11')
- `variants`: Model sizes ['n', 's', 'm', 'l']
- `batch_size`: Batch size (default: 16)

### K-Fold Cross-Validation

Train with 5-fold cross-validation for robust evaluation:

```bash
python kfold/kfold_train.py
```

Merge results from all folds:

```bash
python merge_kfold_results.py
```

### Hyperparameter Tuning

Run hyperparameter optimization sweep:

```bash
python tune.py
```

The sweep configuration is defined in [tune.yaml](tune.yaml). Supports:
- Bayes optimization
- Random search
- Grid search

### Data Preparation

Split dataset into train/val/test:

```bash
python data/data_split.py
```

Create k-fold cross-validation splits:

```bash
python data/kfold_create.py
```

### Visualization

Preview annotations:

```bash
python data/annotation_preview.py
```

Visualize instances:

```bash
python data/instance_vis.py
```

## 📊 Model Training Details

### Training Configuration

- **Epochs**: 100
- **Patience**: 15 (early stopping)
- **Batch Size**: 16
- **Image Size**: 640x640
- **Optimizer**: AdamW
- **Close Mosaic**: 10 epochs

### Data Augmentation

The training pipeline includes:
- Mosaic augmentation
- MixUp
- Random scaling
- Random translation
- HSV color space augmentation
- Flip augmentation

### Class Weights

Custom class weights to handle imbalance:
- Roundabout: 1.32
- Intersection: 1.0

## 📈 Results and Monitoring

All experiments are tracked using Weights & Biases:
- Project: `Road-Intersection-rtx2080`
- K-Fold Project: `Road-Intersection-kfold`
- Tuning Project: `yolo11s-sweep-rtx2080-<method>`

Results are saved in the `run/` directory:
- Training checkpoints
- Validation metrics
- Confusion matrices
- Prediction visualizations

## 🛠️ Utilities

- **bbox_stats_per_class.py**: Analyze bounding box statistics per class
- **bench.py**: Benchmark model performance
- **clear.sh**: Clean up temporary files

## 💾 GPU Memory Management

The training scripts include automatic GPU memory management:
- Memory clearing between training runs
- CUDA cache emptying
- Garbage collection
- Optimal batch size selection

## 📝 Dataset Statistics

For detailed dataset statistics and analysis, see:
- [data/dataset_analysis_report.txt](data/dataset_analysis_report.txt)
- K-fold analysis in `data/kfold/`

## 🤝 Contributing

This is a thesis project. For questions or collaboration inquiries, please open an issue.

## 📄 License

This project is part of a thesis on intersection detection.

## 🙏 Acknowledgments

- [Ultralytics YOLOv11](https://github.com/ultralytics/ultralytics) - Object detection framework
- [Weights & Biases](https://wandb.ai/) - Experiment tracking
- PyTorch and the deep learning community

## 📮 Contact

For questions about this project, please open an issue in the repository.

---

**Note**: This project uses YOLOv11 for road intersection detection. Make sure you have the required pretrained weights (yolo11n.pt, yolo11s.pt) in the project root directory.
