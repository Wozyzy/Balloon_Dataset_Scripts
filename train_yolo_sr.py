"""
YOLOv8 SR Variants Training Script
===================================
Train YOLOv8 object detection on PiSA-SR super-resolution variants.
Supports training on individual configurations, groups, or all 16 variants.

Usage:
    python train_yolo_sr.py --pix 1.0 --sem 1.0     # Single variant
    python train_yolo_sr.py --group 1               # Group 1 (pix=0.0)
    python train_yolo_sr.py --all                   # All 16 variants
    python train_yolo_sr.py --model yolov8s.pt --imgsz 1024
"""

import argparse
from pathlib import Path
from ultralytics import YOLO
import torch


# Paths (relative to script location)
BASE_DIR = Path(__file__).parent.parent.resolve()
RUNS_DIR = BASE_DIR / 'runs' / 'detect'


# 16 parameter combinations
PARAM_GROUPS = {
    1: [(0.0, 0.0), (0.0, 0.5), (0.0, 1.0), (0.0, 1.5)],  # pix=0.0
    2: [(0.5, 0.0), (0.5, 0.5), (0.5, 1.0), (0.5, 1.5)],  # pix=0.5
    3: [(1.0, 0.0), (1.0, 0.5), (1.0, 1.0), (1.0, 1.5)],  # pix=1.0
    4: [(1.5, 0.0), (1.5, 0.5), (1.5, 1.0), (1.5, 1.5)],  # pix=1.5
}


def train_sr_variant(
    pix,
    sem,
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
    Train YOLOv8 on a specific SR variant.

    Args:
        pix: lambda_pix value
        sem: lambda_sem value
        model_name: YOLOv8 model to use (or path to pretrained weights)
        epochs: Maximum training epochs
        imgsz: Input image size
        batch: Batch size
        patience: Early stopping patience
        device: GPU device (0, 1, ...) or 'cpu'
        workers: Number of data loading workers
        pretrained_weights: Path to pretrained weights (optional, for transfer learning)

    Returns:
        Results object or None if failed
    """
    variant_name = f'pix{pix}_sem{sem}'
    data_yaml = BASE_DIR / f'data_sr_{variant_name}.yaml'
    exp_name = f'balloon_sr_{variant_name}'

    print("="*70)
    print(f"YOLOv8 SR Training: {variant_name}")
    print("="*70)
    print(f"Model:      {model_name}")
    print(f"Data:       {data_yaml}")
    print(f"Epochs:     {epochs}")
    print(f"Image size: {imgsz}")
    print(f"Batch:      {batch}")
    print(f"Device:     {device}")
    print(f"Output:     {RUNS_DIR / exp_name}")
    print("="*70)

    # Check if data.yaml exists
    if not data_yaml.exists():
        print(f"\n❌ Data config not found: {data_yaml}")
        print(f"   Please run prepare_sr_yolo.py first to prepare this variant.")
        print(f"   Example: python scripts/prepare_sr_yolo.py --pix {pix} --sem {sem}")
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

            # Hyperparameters (optimized for small dataset)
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
            seed=42,
        )

        print("\n" + "="*70)
        print(f"Training Complete: {variant_name}")
        print("="*70)
        print(f"📊 Results: {results.save_dir}")
        print(f"🏆 Best model: {results.save_dir / 'weights' / 'best.pt'}")

        # GPU memory cleanup
        torch.cuda.empty_cache()

        return results

    except Exception as e:
        print(f"\n❌ Training failed for {variant_name}: {e}")
        torch.cuda.empty_cache()
        return None


def train_group(
    group_id,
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
    Train all SR variants in a group.

    Args:
        group_id: Group number (1-4)
        ... (same as train_sr_variant)

    Returns:
        Number of successfully trained variants
    """
    if group_id not in PARAM_GROUPS:
        print(f"❌ Invalid group ID: {group_id}. Valid: 1, 2, 3, 4")
        return 0

    configs = PARAM_GROUPS[group_id]

    print("="*70)
    print(f"Training Group {group_id}: {len(configs)} configurations")
    print("="*70)
    for pix, sem in configs:
        print(f"   - pix={pix}, sem={sem}")
    print()

    success_count = 0
    for pix, sem in configs:
        results = train_sr_variant(
            pix, sem,
            model_name=model_name,
            epochs=epochs,
            imgsz=imgsz,
            batch=batch,
            patience=patience,
            device=device,
            workers=workers,
            pretrained_weights=pretrained_weights
        )

        if results is not None:
            success_count += 1

        print()  # Blank line between trainings

    print(f"\n🎉 Group {group_id} training complete: {success_count}/{len(configs)} successful")

    return success_count


def train_all(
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
    Train all 16 SR variants.

    Args:
        ... (same as train_sr_variant)

    Returns:
        Number of successfully trained variants
    """
    print("="*70)
    print("Training All SR Variants (16 configurations)")
    print("="*70)

    all_configs = []
    for group_configs in PARAM_GROUPS.values():
        all_configs.extend(group_configs)

    print(f"Total variants: {len(all_configs)}")
    print()

    success_count = 0
    for pix, sem in all_configs:
        results = train_sr_variant(
            pix, sem,
            model_name=model_name,
            epochs=epochs,
            imgsz=imgsz,
            batch=batch,
            patience=patience,
            device=device,
            workers=workers,
            pretrained_weights=pretrained_weights
        )

        if results is not None:
            success_count += 1

        print()  # Blank line between trainings

    print(f"\n🎉 All training complete: {success_count}/{len(all_configs)} successful")

    return success_count


def main():
    parser = argparse.ArgumentParser(description='Train YOLOv8 on SR Variants')

    # Single variant
    parser.add_argument('--pix', type=float, default=None, help='lambda_pix value')
    parser.add_argument('--sem', type=float, default=None, help='lambda_sem value')

    # Group
    parser.add_argument('--group', type=int, default=None,
                        help='Parameter group (1-4)')

    # All variants
    parser.add_argument('--all', action='store_true',
                        help='Train all 16 variants')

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

    print("="*70)
    print("YOLOv8 SR Variants Training")
    print("="*70)
    print(f"Base directory: {BASE_DIR}")
    print(f"Output:         {RUNS_DIR}")
    print("="*70)

    # Training mode
    if args.all:
        # Train all 16 variants
        train_all(
            model_name=args.model,
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            patience=args.patience,
            device=device,
            workers=args.workers,
            pretrained_weights=args.pretrained
        )

    elif args.group is not None:
        # Train specific group
        train_group(
            args.group,
            model_name=args.model,
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            patience=args.patience,
            device=device,
            workers=args.workers,
            pretrained_weights=args.pretrained
        )

    elif args.pix is not None and args.sem is not None:
        # Train single variant
        train_sr_variant(
            args.pix,
            args.sem,
            model_name=args.model,
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            patience=args.patience,
            device=device,
            workers=args.workers,
            pretrained_weights=args.pretrained
        )

    else:
        print("❌ Usage:")
        print("   python train_yolo_sr.py --pix 1.0 --sem 1.0  # Single variant")
        print("   python train_yolo_sr.py --group 1            # Group 1 (pix=0.0)")
        print("   python train_yolo_sr.py --all                # All 16 variants")
        print("\n   Groups:")
        for g, configs in PARAM_GROUPS.items():
            print(f"   Group {g}: {configs}")


if __name__ == '__main__':
    main()
