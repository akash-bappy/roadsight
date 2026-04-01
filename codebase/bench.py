# !/usr/bin/env python3

""" Benchmark YOLO model on Jetson speed/accuracy on various devices and formats 

Installation:
    1. create virtual environment: python -m venv yolovenv
    2. activate virtual environment: source yolovenv/bin/activate
    3. install ultralytics on jetson: https://docs.ultralytics.com/guides/nvidia-jetson/

Usage:
    python bench.py

"""

from ultralytics.utils.benchmarks import benchmark

# Benchmark on FP32
benchmark(model="/home/ubuntu/thesis-Intersection/yolo/run/baseline/yolo11s/yolo11s-16/weights/best.pt", data="/home/ubuntu/thesis-Intersection/yolo/data/data.yaml", imgsz=640, half=False, device=0)

# Benchmark on FP16
benchmark(model="/home/ubuntu/thesis-Intersection/yolo/run/baseline/yolo11s/yolo11s-16/weights/best.pt", data="/home/ubuntu/thesis-Intersection/yolo/data/data.yaml", imgsz=640, half=True, device=1)

# Benchmark on INT8
benchmark(model="/home/ubuntu/thesis-Intersection/yolo/run/baseline/yolo11s/yolo11s-16/weights/best.pt", data="/home/ubuntu/thesis-Intersection/yolo/data/data.yaml", imgsz=640, half=False, device=0, int8=True)

# Benchmark specific export format
# benchmark(model="/home/ubuntu/thesis-Intersection/yolo/run/baseline/yolo11s/yolo11s-16/weights/best.pt", data="/home/ubuntu/thesis-Intersection/yolo/data/data.yaml", imgsz=640, format="onnx")