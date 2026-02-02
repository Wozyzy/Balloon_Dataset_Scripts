"""
Train YOLOv8 on SR-Enhanced Balloon Datasets
=============================================
Train YOLOv8 models on PISA-SR upscaled datasets.

Usage:
    python train_sr_balloon.py --all --epochs 100 --patience 20
    python train_sr_balloon.py --scale 16x_to_4x --seed 42
    python train_sr_balloon.py --all --seed 1 --device 0
"""

import argparse
from pathlib import Path
from ultralytics import YOLO
import torch


# Paths (relative to script location)
BASE_DIR = Path(__file__).parent.parent.resolve()
RUNS_DIR = BASE_DIR / 'runs' / 'detect'

# SR training configurations
SR_CONFIGS = {
    '16x_to_4x': {
        'data_yaml': BASE_DIR / 'data_sr_16x_to_4x.yaml',
        'description': 'SR 16x->4x (~512px)',
    },
    '8x_to_2x': {
        'data_yaml': BASE_DIR / 'data_sr_8x_to_2x.yaml',
        'description': 'SR 8x->2x (~1024px)',
    },
    '4x_to_1x': {
        'data_yaml': BASE_DIR / 'data_sr_4x_to_1x.yaml',
        'description': 'SR 4x->1x (~2048px)',
    },
}


def train_sr_model(
    scale_key,
    seed=42,
    model_name='yolov8n.pt',
    epochs=100,
    imgsz=640,
    batch=16,
    patience=20,
    device=0,
    workers=8,
):
    """
    Train YOLOv8 on SR-enhanced dataset.

    Args:
        scale_key: SR configuration key (e.g., '16x_to_4x')
        seed: Random seed for reproducibility
        model_name: YOLOv8 model to use
        epochs: Maximum training epochs
        imgsz: Input image size
        batch: Batch size
        patience: Early stopping patience
        device: GPU device (0, 1, ...) or 'cpu'
        workers: Number of data loading workers

    Returns:
        Results object or None if failed
    """
    config = SR_CONFIGS[scale_key]
    data_yaml = config['data_yaml']
    description = config['description']

    # Create experiment name
    if seed == 42:
        exp_name = f'balloon_sr_{scale_key}'
    else:
        exp_name = f'balloon_sr_{scale_key}_seed{seed}'

    print("="*70)
    print(f"YOLOv8 Training: SR {scale_key}")
    print("="*70)
    print(f"Description: {description}")
    print(f"Model:       {model_name}")
    print(f"Data:        {data_yaml}")
    print(f"Epochs:      {epochs}")
    print(f"Image size:  {imgsz}")
    print(f"Batch:       {batch}")
    print(f"Patience:    {patience}")
    print(f"Device:      {device}")
    print(f"Seed:        {seed}")
    print(f"Output:      {RUNS_DIR / exp_name}")
    print("="*70)

    # Check if data.yaml exists
    if not data_yaml.exists():
        print(f"\nError: Data config not found: {data_yaml}")
        print(f"  Please run create_sr_data_yamls.py first")
        return None

    # Load model
    print(f"\nLoading YOLOv8 model: {model_name}")
    model = YOLO(model_name)

    # Training
    print(f"\nStarting training...")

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

            # Hyperparameters (same as baseline training)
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
        print(f"Training Complete: SR {scale_key}")
        print("="*70)
        print(f"Results: {results.save_dir}")
        print(f"Best model: {results.save_dir / 'weights' / 'best.pt'}")

        # GPU memory cleanup
        torch.cuda.empty_cache()

        return results

    except Exception as e:
        print(f"\nTraining failed for SR {scale_key}: {e}")
        torch.cuda.empty_cache()
        return None


def main():
    parser = argparse.ArgumentParser(description='Train YOLOv8 on SR-Enhanced Datasets')

    # Scale selection
    parser.add_argument('--scale', type=str, default=None,
                        help='Single scale: 16x_to_4x, 8x_to_2x, or 4x_to_1x')
    parser.add_argument('--all', action='store_true',
                        help='Train all three SR models')

    # Seed settings
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed (default: 42)')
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

    args = parser.parse_args()

    # Convert device to int if numeric
    device = int(args.device) if args.device.isdigit() else args.device

    # Handle seed
    if args.random_seed:
        import time
        seed = int(time.time() * 1000) % 100000
        print(f"\nUsing random seed: {seed}")
    else:
        seed = args.seed

    # Determine which scales to train
    if args.all:
        scales = ['16x_to_4x', '8x_to_2x', '4x_to_1x']
    elif args.scale:
        if args.scale not in SR_CONFIGS:
            print(f"Error: Invalid scale '{args.scale}'")
            print(f"Valid options: {list(SR_CONFIGS.keys())}")
            return
        scales = [args.scale]
    else:
        print("Usage:")
        print("  python train_sr_balloon.py --all --epochs 100 --patience 20")
        print("  python train_sr_balloon.py --scale 16x_to_4x --seed 42")
        print("  python train_sr_balloon.py --all --seed 1 --device 0")
        print("\nAvailable scales:")
        for key, config in SR_CONFIGS.items():
            print(f"  {key}: {config['description']}")
        return

    print("="*70)
    print("YOLOv8 SR Model Training")
    print("="*70)
    print(f"Base directory: {BASE_DIR}")
    print(f"Scales:         {scales}")
    print(f"Seed:           {seed}")
    print(f"Output:         {RUNS_DIR}")
    print("="*70)
    print()

    # Train all scales (smallest to largest)
    success_count = 0
    for scale in scales:
        results = train_sr_model(
            scale,
            seed=seed,
            model_name=args.model,
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            patience=args.patience,
            device=device,
            workers=args.workers,
        )

        if results is not None:
            success_count += 1

        print()  # Blank line between trainings

    print("="*70)
    print("COMPLETED!")
    print("="*70)
    print(f"Successfully trained: {success_count}/{len(scales)} models")


if __name__ == '__main__':
    main()
