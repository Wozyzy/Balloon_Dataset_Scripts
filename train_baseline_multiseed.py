"""
Train YOLOv8 Baseline (Original Resolution) with Multiple Seeds
================================================================
Train baseline model on original balloon dataset with different seeds.

Usage:
    python train_baseline_multiseed.py --seed 1
    python train_baseline_multiseed.py --seeds 1 27228 80915 98912
    python train_baseline_multiseed.py --random-seed
"""

import argparse
from pathlib import Path
from ultralytics import YOLO
import torch


# Paths (relative to script location)
BASE_DIR = Path(__file__).parent.parent.resolve()
DATA_YAML = BASE_DIR / 'data.yaml'
RUNS_DIR = BASE_DIR / 'runs' / 'detect'


def train_baseline_with_seed(
    seed,
    model_name='yolov8n.pt',
    epochs=100,
    imgsz=640,
    batch=16,
    patience=20,
    device=0,
    workers=8,
    pretrained_weights=None
):
    """
    Train YOLOv8 baseline on original resolution with specific seed.

    Args:
        seed: Random seed for reproducibility
        model_name: YOLOv8 model to use
        epochs: Maximum training epochs
        imgsz: Input image size
        batch: Batch size
        patience: Early stopping patience
        device: GPU device (0, 1, ...) or 'cpu'
        workers: Number of data loading workers
        pretrained_weights: Path to pretrained weights (optional)

    Returns:
        Results object or None if failed
    """
    # Create experiment name with seed
    exp_name = f'balloon_baseline_seed{seed}'

    print("="*70)
    print(f"YOLOv8 Baseline Training (Original Resolution): Seed {seed}")
    print("="*70)
    print(f"Model:      {model_name}")
    print(f"Data:       {DATA_YAML}")
    print(f"Epochs:     {epochs}")
    print(f"Image size: {imgsz}")
    print(f"Batch:      {batch}")
    print(f"Device:     {device}")
    print(f"Seed:       {seed}")
    print(f"Output:     {RUNS_DIR / exp_name}")
    print("="*70)

    # Check if data.yaml exists
    if not DATA_YAML.exists():
        print(f"\n❌ Data config not found: {DATA_YAML}")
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
            data=str(DATA_YAML),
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

            # Hyperparameters (same as multiscale training)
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
        print(f"Training Complete: Baseline Seed {seed}")
        print("="*70)
        print(f"📊 Results: {results.save_dir}")
        print(f"🏆 Best model: {results.save_dir / 'weights' / 'best.pt'}")

        # GPU memory cleanup
        torch.cuda.empty_cache()

        return results

    except Exception as e:
        print(f"\n❌ Training failed for seed {seed}: {e}")
        torch.cuda.empty_cache()
        return None


def main():
    parser = argparse.ArgumentParser(description='Train YOLOv8 Baseline with Multiple Seeds')

    # Seed selection
    parser.add_argument('--seed', type=int, default=None,
                        help='Train with single seed')
    parser.add_argument('--seeds', type=int, nargs='+', default=None,
                        help='Train with multiple seeds (e.g., --seeds 1 27228 80915)')
    parser.add_argument('--random-seed', action='store_true',
                        help='Use random seed')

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

    args = parser.parse_args()

    # Convert device to int if numeric
    device = int(args.device) if args.device.isdigit() else args.device

    # Determine seeds to train
    seeds_to_train = []

    if args.seeds is not None:
        seeds_to_train = args.seeds
    elif args.seed is not None:
        seeds_to_train = [args.seed]
    elif args.random_seed:
        import time
        seed = int(time.time() * 1000) % 100000
        print(f"\n🎲 Using random seed: {seed}")
        seeds_to_train = [seed]
    else:
        print("❌ Error: Must specify --seed, --seeds, or --random-seed")
        print("\nUsage:")
        print("   python train_baseline_multiseed.py --seed 1")
        print("   python train_baseline_multiseed.py --seeds 1 27228 80915 98912")
        print("   python train_baseline_multiseed.py --random-seed")
        return

    print("="*70)
    print("YOLOv8 Baseline Multi-Seed Training")
    print("="*70)
    print(f"Base directory: {BASE_DIR}")
    print(f"Data config:    {DATA_YAML}")
    print(f"Seeds:          {seeds_to_train}")
    print(f"Output:         {RUNS_DIR}")
    print("="*70)
    print()

    # Train all seeds
    success_count = 0
    for seed in seeds_to_train:
        results = train_baseline_with_seed(
            seed,
            model_name=args.model,
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            patience=args.patience,
            device=device,
            workers=args.workers,
            pretrained_weights=args.pretrained
        )

        if results is not None:
            success_count += 1

        print()  # Blank line between trainings

    print(f"\n🎉 All training complete: {success_count}/{len(seeds_to_train)} successful")


if __name__ == '__main__':
    main()
