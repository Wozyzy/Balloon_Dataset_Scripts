"""
YOLOv8 Baseline Training Script
================================
Train YOLOv8 object detection on original balloon dataset.

Usage:
    python train_yolo_baseline.py
    python train_yolo_baseline.py --model yolov8s.pt
    python train_yolo_baseline.py --imgsz 1024 --batch 8
    python train_yolo_baseline.py --epochs 200 --patience 50
"""

import argparse
from pathlib import Path
from ultralytics import YOLO


# Paths (relative to script location)
BASE_DIR = Path(__file__).parent.parent.resolve()
DATA_YAML = BASE_DIR / 'data.yaml'
RUNS_DIR = BASE_DIR / 'runs' / 'detect'


def train_baseline(
    model_name='yolov8n.pt',
    epochs=100,
    imgsz=640,
    batch=16,
    patience=20,
    device=0,
    workers=8,
    name='balloon_baseline'
):
    """
    Train YOLOv8 on balloon dataset.

    Args:
        model_name: YOLOv8 model to use (n/s/m/l/x)
        epochs: Maximum training epochs
        imgsz: Input image size
        batch: Batch size
        patience: Early stopping patience
        device: GPU device (0, 1, ...) or 'cpu'
        workers: Number of data loading workers
        name: Experiment name
    """
    print("="*70)
    print("YOLOv8 Baseline Training: Balloon Dataset")
    print("="*70)
    print(f"Model:      {model_name}")
    print(f"Data:       {DATA_YAML}")
    print(f"Epochs:     {epochs}")
    print(f"Image size: {imgsz}")
    print(f"Batch:      {batch}")
    print(f"Device:     {device}")
    print(f"Output:     {RUNS_DIR / name}")
    print("="*70)

    # Check if data.yaml exists
    if not DATA_YAML.exists():
        raise FileNotFoundError(f"Data config not found: {DATA_YAML}")

    # Load model
    print(f"\n🔧 Loading YOLOv8 model: {model_name}...")
    model = YOLO(model_name)

    # Training configuration
    print(f"\n🚀 Starting training...")
    results = model.train(
        data=str(DATA_YAML),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        name=name,
        device=device,
        workers=workers,
        patience=patience,
        save=True,
        save_period=10,  # Save checkpoint every 10 epochs
        plots=True,
        val=True,

        # Hyperparameters (optimized for small dataset)
        lr0=0.01,          # Initial learning rate
        lrf=0.01,          # Final learning rate factor
        momentum=0.937,    # SGD momentum
        weight_decay=0.0005,
        warmup_epochs=3,   # Warmup epochs
        warmup_momentum=0.8,

        # Data augmentation (important for small dataset)
        hsv_h=0.015,       # HSV-Hue augmentation
        hsv_s=0.7,         # HSV-Saturation augmentation
        hsv_v=0.4,         # HSV-Value augmentation
        degrees=0.0,       # Rotation (+/- deg)
        translate=0.1,     # Translation (+/- fraction)
        scale=0.5,         # Scaling (+/- gain)
        shear=0.0,         # Shear (+/- deg)
        perspective=0.0,   # Perspective (+/- fraction)
        flipud=0.0,        # Vertical flip probability
        fliplr=0.5,        # Horizontal flip probability
        mosaic=1.0,        # Mosaic augmentation probability
        mixup=0.0,         # Mixup augmentation probability
        copy_paste=0.0,    # Copy-paste augmentation probability

        # Other settings
        amp=True,          # Automatic Mixed Precision training
        verbose=True,      # Verbose output
        seed=42,           # Random seed for reproducibility
    )

    print("\n" + "="*70)
    print("Training Complete!")
    print("="*70)
    print(f"\n📊 Results saved to: {results.save_dir}")
    print(f"\n📈 Best model weights:")
    print(f"   {results.save_dir / 'weights' / 'best.pt'}")
    print(f"\n📉 Training plots:")
    print(f"   {results.save_dir / 'results.png'}")
    print(f"   {results.save_dir / 'confusion_matrix.png'}")

    # Validation results
    print(f"\n✅ Final Validation Metrics:")
    if hasattr(results, 'results_dict'):
        metrics = results.results_dict
        print(f"   mAP@0.5:      {metrics.get('metrics/mAP50(B)', 'N/A')}")
        print(f"   mAP@0.5:0.95: {metrics.get('metrics/mAP50-95(B)', 'N/A')}")
        print(f"   Precision:    {metrics.get('metrics/precision(B)', 'N/A')}")
        print(f"   Recall:       {metrics.get('metrics/recall(B)', 'N/A')}")

    print("\n🎯 Next steps:")
    print("   1. Validate: yolo detect val model={}/weights/best.pt data=data.yaml".format(results.save_dir))
    print("   2. Predict:  yolo detect predict model={}/weights/best.pt source=balloon/val".format(results.save_dir))
    print("   3. Export:   yolo export model={}/weights/best.pt format=onnx".format(results.save_dir))

    return results


def main():
    parser = argparse.ArgumentParser(description='Train YOLOv8 on Balloon Dataset (Baseline)')

    # Model selection
    parser.add_argument('--model', type=str, default='yolov8n.pt',
                        choices=['yolov8n.pt', 'yolov8s.pt', 'yolov8m.pt', 'yolov8l.pt', 'yolov8x.pt'],
                        help='YOLOv8 model size (n/s/m/l/x). Default: yolov8n.pt (fastest)')

    # Training parameters
    parser.add_argument('--epochs', type=int, default=100,
                        help='Number of training epochs (default: 100)')
    parser.add_argument('--imgsz', type=int, default=640,
                        help='Input image size (default: 640)')
    parser.add_argument('--batch', type=int, default=16,
                        help='Batch size (default: 16)')
    parser.add_argument('--patience', type=int, default=20,
                        help='Early stopping patience (default: 20)')

    # Device settings
    parser.add_argument('--device', type=str, default='0',
                        help='GPU device (0, 1, ...) or cpu (default: 0)')
    parser.add_argument('--workers', type=int, default=8,
                        help='Number of data loading workers (default: 8)')

    # Experiment name
    parser.add_argument('--name', type=str, default='balloon_baseline',
                        help='Experiment name (default: balloon_baseline)')

    args = parser.parse_args()

    # Convert device to int if numeric
    device = int(args.device) if args.device.isdigit() else args.device

    # Train model
    train_baseline(
        model_name=args.model,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        patience=args.patience,
        device=device,
        workers=args.workers,
        name=args.name
    )


if __name__ == '__main__':
    main()