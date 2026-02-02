"""
YOLOv8 Multi-Scale Training Script
===================================
Train YOLOv8 object detection on downsampled balloon datasets.
Supports training on individual scales or all scales sequentially.

Usage:
    python train_yolo_multiscale.py --scale 2      # Single scale
    python train_yolo_multiscale.py --scales 2 4 8 16  # Multiple scales
    python train_yolo_multiscale.py --all          # All 4 scales
    python train_yolo_multiscale.py --all --random-seed  # Random seed (folders: balloon_lr_*_seed12345)
    python train_yolo_multiscale.py --all --seed 777     # Specific seed
"""

import argparse
from pathlib import Path
from ultralytics import YOLO
import torch


# Paths (relative to script location)
BASE_DIR = Path(__file__).parent.parent.resolve()
RUNS_DIR = BASE_DIR / 'runs' / 'detect'

# Scale-adaptive imgsz for fair comparison across all experiments
SCALE_ADAPTIVE_IMGSZ = {
    16: 320,   # 64px  → 320 (minimum practical for YOLO)
    8:  320,   # 128px → 320 (minimum practical)
    4:  320,   # 256px → 320 (close to native)
    2:  640,   # 512px → 640 (close to native)
    1:  1280,  # 1024px → 1280 (preserve full detail)
}


def train_lr_model(
    scale_factor,
    model_name='yolov8n.pt',
    epochs=100,
    imgsz=None,  # Will use scale-adaptive imgsz if None
    batch=16,
    patience=20,
    device=0,
    workers=8,
    pretrained_weights=None,
    seed=42
):
    """
    Train YOLOv8 on a downsampled dataset.

    Args:
        scale_factor: Downsampling scale (2, 4, 8, or 16)
        model_name: YOLOv8 model to use (or path to pretrained weights)
        epochs: Maximum training epochs
        imgsz: Input image size (None = use scale-adaptive)
        batch: Batch size
        patience: Early stopping patience
        device: GPU device (0, 1, ...) or 'cpu'
        workers: Number of data loading workers
        pretrained_weights: Path to pretrained weights (optional)
        seed: Random seed for reproducibility (default: 42)

    Returns:
        Results object or None if failed
    """
    # Use scale-adaptive imgsz if not specified
    if imgsz is None:
        imgsz = SCALE_ADAPTIVE_IMGSZ.get(scale_factor, 640)

    # Paths
    if scale_factor == 4:
        data_yaml = BASE_DIR / 'data_lr_4x.yaml'
    else:
        data_yaml = BASE_DIR / f'data_lr_{scale_factor}x.yaml'

    # Create experiment name with seed info
    if seed == 42:
        exp_name = f'balloon_lr_{scale_factor}x'
    else:
        exp_name = f'balloon_lr_{scale_factor}x_seed{seed}'

    print("="*70)
    print(f"YOLOv8 Multi-Scale Training: 1/{scale_factor}x")
    print("="*70)
    print(f"Model:      {model_name}")
    print(f"Data:       {data_yaml}")
    print(f"Epochs:     {epochs}")
    print(f"Image size: {imgsz}")
    print(f"Batch:      {batch}")
    print(f"Device:     {device}")
    print(f"Seed:       {seed}")
    print(f"Output:     {RUNS_DIR / exp_name}")
    print("="*70)

    # Check if data.yaml exists
    if not data_yaml.exists():
        print(f"\n❌ Data config not found: {data_yaml}")
        print(f"   Please run create_data_yamls.py first.")
        return None

    # Load model
    print(f"\n🔧 Loading YOLOv8 model...")
    if pretrained_weights and Path(pretrained_weights).exists():
        print(f"   Using pretrained weights: {pretrained_weights}")
        model = YOLO(pretrained_weights)
    else:
        print(f"   Using base model: {model_name}")
        model = YOLO(model_name)

    # Training configuration
    print(f"\n🚀 Starting training...")

    try:
        results = model.train(
            data=str(data_yaml),
            epochs=epochs,
            imgsz=imgsz,
            batch=batch,
            name=exp_name,
            device=device,
            workers=workers,
            patience=patience,
            save=True,
            save_period=10,
            plots=True,
            val=True,

            # Hyperparameters (same as SR training for consistency)
            lr0=0.01,
            lrf=0.01,
            momentum=0.937,
            weight_decay=0.0005,
            warmup_epochs=3,
            warmup_momentum=0.8,

            # Data augmentation
            hsv_h=0.015,
            hsv_s=0.7,
            hsv_v=0.4,
            degrees=0.0,
            translate=0.1,
            scale=0.5,
            shear=0.0,
            perspective=0.0,
            flipud=0.0,
            fliplr=0.5,
            mosaic=1.0,
            mixup=0.0,
            copy_paste=0.0,

            # Other settings
            amp=True,
            verbose=True,
            seed=seed,
        )

        print("\n" + "="*70)
        print(f"Training Complete: 1/{scale_factor}x scale")
        print("="*70)
        print(f"📊 Results: {results.save_dir}")
        print(f"🏆 Best model: {results.save_dir / 'weights' / 'best.pt'}")

        # GPU memory cleanup
        torch.cuda.empty_cache()

        return results

    except Exception as e:
        print(f"\n❌ Training failed for scale {scale_factor}x: {e}")
        torch.cuda.empty_cache()
        return None


def train_all(
    model_name='yolov8n.pt',
    epochs=100,
    imgsz=640,
    batch=16,
    patience=20,
    device=0,
    workers=8,
    pretrained_weights=None,
    seed=42
):
    """
    Train all downsampled scales (2, 4, 8, 16).

    Args:
        ... (same as train_lr_model)

    Returns:
        Number of successfully trained models
    """
    scales = [16, 8, 4, 2]  # Train from smallest to largest

    print("="*70)
    print("Training All Multi-Scale Models")
    print("="*70)
    print(f"Scales: {scales} (smallest to largest)")
    print(f"Seed: {seed}")
    print()

    success_count = 0
    for scale in scales:
        results = train_lr_model(
            scale,
            model_name=model_name,
            epochs=epochs,
            imgsz=imgsz,
            batch=batch,
            patience=patience,
            device=device,
            workers=workers,
            pretrained_weights=pretrained_weights,
            seed=seed
        )

        if results is not None:
            success_count += 1

        print()  # Blank line between trainings

    print(f"\n🎉 All training complete: {success_count}/{len(scales)} successful")

    return success_count


def main():
    parser = argparse.ArgumentParser(description='Train YOLOv8 on Multi-Scale Datasets')

    # Scale selection
    parser.add_argument('--scale', type=int, default=None,
                        help='Train single scale (2, 4, 8, or 16)')
    parser.add_argument('--scales', type=int, nargs='+', default=None,
                        help='Train multiple scales (e.g., --scales 2 4 8 16)')
    parser.add_argument('--all', action='store_true',
                        help='Train all 4 scales')

    # Model selection
    parser.add_argument('--model', type=str, default='yolov8n.pt',
                        help='YOLOv8 model (n/s/m/l/x) or path to weights')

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

    # Transfer learning
    parser.add_argument('--pretrained', type=str, default=None,
                        help='Path to pretrained weights for transfer learning')

    # Random seed
    parser.add_argument('--random-seed', action='store_true',
                        help='Use random seed instead of fixed seed (42)')
    parser.add_argument('--seed', type=int, default=None,
                        help='Specific seed value to use (overrides --random-seed)')

    args = parser.parse_args()

    # Convert device to int if numeric
    device = int(args.device) if args.device.isdigit() else args.device

    # Determine seed
    if args.seed is not None:
        seed = args.seed
    elif args.random_seed:
        import random
        import time
        seed = int(time.time() * 1000) % 100000  # Random seed from timestamp
        print(f"\n🎲 Using random seed: {seed}")
    else:
        seed = 42  # Default fixed seed

    print("="*70)
    print("YOLOv8 Multi-Scale Training")
    print("="*70)
    print(f"Base directory: {BASE_DIR}")
    print(f"Output:         {RUNS_DIR}")
    print("="*70)

    # Training mode
    if args.all:
        # Train all scales
        train_all(
            model_name=args.model,
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            patience=args.patience,
            device=device,
            workers=args.workers,
            pretrained_weights=args.pretrained,
            seed=seed
        )

    elif args.scales is not None:
        # Train specific scales
        success_count = 0
        for scale in args.scales:
            results = train_lr_model(
                scale,
                model_name=args.model,
                epochs=args.epochs,
                imgsz=args.imgsz,
                batch=args.batch,
                patience=args.patience,
                device=device,
                workers=args.workers,
                pretrained_weights=args.pretrained,
                seed=seed
            )
            if results is not None:
                success_count += 1
            print()

        print(f"\n🎉 Training complete: {success_count}/{len(args.scales)} successful")

    elif args.scale is not None:
        # Train single scale
        train_lr_model(
            args.scale,
            model_name=args.model,
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            patience=args.patience,
            device=device,
            workers=args.workers,
            pretrained_weights=args.pretrained,
            seed=seed
        )

    else:
        print("❌ Usage:")
        print("   python train_yolo_multiscale.py --scale 2       # Single scale")
        print("   python train_yolo_multiscale.py --scales 2 4 8 16  # Multiple")
        print("   python train_yolo_multiscale.py --all           # All scales")


if __name__ == '__main__':
    main()
