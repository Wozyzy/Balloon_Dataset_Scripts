"""
Train YOLOv8 on SR Multi-Parameter Datasets
===========================================
Train YOLOv8 models on 48 SR datasets with different (lambda_pix, lambda_sem)
combinations across three resolution scales.

Usage:
    # Single combination
    python train_sr_multiparam.py --scale 16x_to_4x --pix 1.0 --sem 1.0 --epochs 100 --patience 20

    # One group for one scale (4 models)
    python train_sr_multiparam.py --scale 16x_to_4x --group 1 --epochs 100 --patience 20

    # All combinations for one scale (16 models)
    python train_sr_multiparam.py --scale 16x_to_4x --all-params --epochs 100 --patience 20

    # One group for all scales (12 models)
    python train_sr_multiparam.py --all-scales --group 1 --epochs 100 --patience 20

    # All 48 models
    python train_sr_multiparam.py --all-scales --all-params --epochs 100 --patience 20
"""

import argparse
from pathlib import Path
from ultralytics import YOLO
import torch


# Paths
BASE_DIR = Path(__file__).parent.parent.resolve()
RUNS_DIR = BASE_DIR / 'runs' / 'detect'

# Parameter groups (16 combinations total)
PARAM_GROUPS = {
    1: [(0.0, 0.0), (0.0, 0.5), (0.0, 1.0), (0.0, 1.5)],  # pix=0.0
    2: [(0.5, 0.0), (0.5, 0.5), (0.5, 1.0), (0.5, 1.5)],  # pix=0.5
    3: [(1.0, 0.0), (1.0, 0.5), (1.0, 1.0), (1.0, 1.5)],  # pix=1.0
    4: [(1.5, 0.0), (1.5, 0.5), (1.5, 1.0), (1.5, 1.5)],  # pix=1.5
}

# Scale-adaptive imgsz for fair comparison across all experiments
SCALE_ADAPTIVE_IMGSZ = {
    '16x_to_4x': 320,   # 256-376px → 320 (consistent with 4x baseline)
    '8x_to_2x':  640,   # ~512px → 640 (match 2x baseline)
    '4x_to_1x':  1280,  # ~1024px → 1280 (match 1x baseline, preserve SR detail!)
}

# SR scale configurations
SR_SCALES = {
    '16x_to_4x': {
        'description': 'SR 16x->4x (~512px)',
        'target_scale': '4x',
        'imgsz': SCALE_ADAPTIVE_IMGSZ['16x_to_4x'],
    },
    '8x_to_2x': {
        'description': 'SR 8x->2x (~1024px)',
        'target_scale': '2x',
        'imgsz': SCALE_ADAPTIVE_IMGSZ['8x_to_2x'],
    },
    '4x_to_1x': {
        'description': 'SR 4x->1x (~2048px)',
        'target_scale': '1x',
        'imgsz': SCALE_ADAPTIVE_IMGSZ['4x_to_1x'],
    },
}


def train_sr_model(
    scale_key,
    lambda_pix,
    lambda_sem,
    seed=42,
    model_name='yolov8n.pt',
    epochs=100,
    imgsz=None,  # Will use scale-adaptive imgsz if None
    batch=16,
    patience=20,
    device=0,
    workers=8,
):
    """Train YOLOv8 on SR dataset with specific parameters."""
    config = SR_SCALES[scale_key]
    description = config['description']

    # Use scale-adaptive imgsz if not specified
    if imgsz is None:
        imgsz = config['imgsz']

    # Data YAML path
    data_yaml = BASE_DIR / f'data_sr_{scale_key}_pix{lambda_pix}_sem{lambda_sem}.yaml'

    # Create experiment name
    if seed == 42:
        exp_name = f'balloon_sr_{scale_key}_pix{lambda_pix}_sem{lambda_sem}'
    else:
        exp_name = f'balloon_sr_{scale_key}_pix{lambda_pix}_sem{lambda_sem}_seed{seed}'

    print("="*70)
    print(f"YOLOv8 Training: SR {scale_key} (pix={lambda_pix}, sem={lambda_sem})")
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

    if not data_yaml.exists():
        print(f"\n❌ Error: Data config not found: {data_yaml}")
        print(f"   Please run prepare_sr_multiparam_yolo.py first")
        return None

    print(f"\nLoading YOLOv8 model: {model_name}")
    model = YOLO(model_name)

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

            # Hyperparameters (same as baseline)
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
        print(f"Training Complete: SR {scale_key} (pix={lambda_pix}, sem={lambda_sem})")
        print("="*70)
        print(f"Results: {results.save_dir}")
        print(f"Best model: {results.save_dir / 'weights' / 'best.pt'}")

        torch.cuda.empty_cache()
        return results

    except Exception as e:
        print(f"\n❌ Training failed for SR {scale_key} (pix={lambda_pix}, sem={lambda_sem}): {e}")
        torch.cuda.empty_cache()
        return None


def main():
    parser = argparse.ArgumentParser(description='Train YOLOv8 on SR Multi-Parameter Datasets')

    # Scale selection
    parser.add_argument('--scale', type=str, default=None,
                        help='Single scale: 16x_to_4x, 8x_to_2x, or 4x_to_1x')
    parser.add_argument('--all-scales', action='store_true',
                        help='Train all three scales')

    # Parameter selection
    parser.add_argument('--pix', type=float, default=None,
                        help='lambda_pix value')
    parser.add_argument('--sem', type=float, default=None,
                        help='lambda_sem value')
    parser.add_argument('--all-params', action='store_true',
                        help='Train all 16 parameter combinations')
    parser.add_argument('--group', type=int, default=None, choices=[1, 2, 3, 4],
                        help='Train one parameter group (1-4, 4 combinations each)')

    # Training parameters
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed (default: 42)')
    parser.add_argument('--random-seed', action='store_true',
                        help='Use random seed')

    parser.add_argument('--model', type=str, default='yolov8n.pt',
                        help='YOLOv8 model')
    parser.add_argument('--epochs', type=int, default=100,
                        help='Training epochs (default: 100)')
    parser.add_argument('--imgsz', type=int, default=None,
                        help='Input image size (default: 640)')
    parser.add_argument('--batch', type=int, default=16,
                        help='Batch size (default: 16)')
    parser.add_argument('--patience', type=int, default=20,
                        help='Early stopping patience (default: 20)')
    parser.add_argument('--device', type=str, default='0',
                        help='GPU device (default: 0)')
    parser.add_argument('--workers', type=int, default=8,
                        help='Data loading workers (default: 8)')

    args = parser.parse_args()

    device = int(args.device) if args.device.isdigit() else args.device

    if args.random_seed:
        import time
        seed = int(time.time() * 1000) % 100000
        print(f"\nUsing random seed: {seed}")
    else:
        seed = args.seed

    # Determine which scales to process
    if args.all_scales:
        scales = ['16x_to_4x', '8x_to_2x', '4x_to_1x']
    elif args.scale:
        if args.scale not in SR_SCALES:
            print(f"Error: Invalid scale '{args.scale}'")
            print(f"Valid options: {list(SR_SCALES.keys())}")
            return
        scales = [args.scale]
    else:
        print("\nUsage:")
        print("  Single combination:")
        print("    python train_sr_multiparam.py --scale 16x_to_4x --pix 1.0 --sem 1.0 --epochs 100")
        print("\n  One group for one scale (4 models):")
        print("    python train_sr_multiparam.py --scale 16x_to_4x --group 1 --epochs 100")
        print("\n  All combinations for one scale (16 models):")
        print("    python train_sr_multiparam.py --scale 16x_to_4x --all-params --epochs 100")
        print("\n  One group for all scales (12 models):")
        print("    python train_sr_multiparam.py --all-scales --group 1 --epochs 100")
        print("\n  All 48 models:")
        print("    python train_sr_multiparam.py --all-scales --all-params --epochs 100")
        print("\nAvailable scales:")
        for key, config in SR_SCALES.items():
            print(f"  {key}: {config['description']}")
        return

    # Determine which parameter combinations to process
    if args.all_params:
        param_combinations = []
        for group_params in PARAM_GROUPS.values():
            param_combinations.extend(group_params)
    elif args.group:
        param_combinations = PARAM_GROUPS[args.group]
    elif args.pix is not None and args.sem is not None:
        param_combinations = [(args.pix, args.sem)]
    else:
        print("\nError: Must specify parameters (--pix and --sem, --all-params, or --group)")
        return

    print("="*70)
    print("YOLOv8 SR Multi-Parameter Model Training")
    print("="*70)
    print(f"Base directory: {BASE_DIR}")
    print(f"Scales:         {scales}")
    print(f"Parameters:     {len(param_combinations)} combinations")
    if len(param_combinations) <= 4:
        for pix, sem in param_combinations:
            print(f"                - pix={pix}, sem={sem}")
    print(f"Total models:   {len(scales) * len(param_combinations)}")
    print(f"Seed:           {seed}")
    print(f"Epochs:         {args.epochs}")
    print(f"Patience:       {args.patience}")
    print("="*70)
    print()

    # Train each scale × parameter combination
    success_count = 0
    total_count = 0
    for scale in scales:
        for lambda_pix, lambda_sem in param_combinations:
            total_count += 1
            print(f"\n{'='*70}")
            print(f"MODEL {total_count}/{len(scales) * len(param_combinations)}")
            print(f"{'='*70}")

            results = train_sr_model(
                scale,
                lambda_pix,
                lambda_sem,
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
            print()

    print("="*70)
    print("COMPLETED!")
    print("="*70)
    print(f"Successfully trained: {success_count}/{total_count} models")


if __name__ == '__main__':
    main()
"""
Train YOLOv8 on SR Multi-Parameter Datasets
===========================================
Train YOLOv8 models on 48 SR datasets with different (lambda_pix, lambda_sem)
combinations across three resolution scales.

Usage:
    # Single combination
    python train_sr_multiparam.py --scale 16x_to_4x --pix 1.0 --sem 1.0 --epochs 100 --patience 20

    # One group for one scale (4 models)
    python train_sr_multiparam.py --scale 16x_to_4x --group 1 --epochs 100 --patience 20

    # All combinations for one scale (16 models)
    python train_sr_multiparam.py --scale 16x_to_4x --all-params --epochs 100 --patience 20

    # One group for all scales (12 models)
    python train_sr_multiparam.py --all-scales --group 1 --epochs 100 --patience 20

    # All 48 models
    python train_sr_multiparam.py --all-scales --all-params --epochs 100 --patience 20
"""

import argparse
from pathlib import Path
from ultralytics import YOLO
import torch


# Paths
BASE_DIR = Path(__file__).parent.parent.resolve()
RUNS_DIR = BASE_DIR / 'runs' / 'detect'

# Parameter groups (16 combinations total)
PARAM_GROUPS = {
    1: [(0.0, 0.0), (0.0, 0.5), (0.0, 1.0), (0.0, 1.5)],  # pix=0.0
    2: [(0.5, 0.0), (0.5, 0.5), (0.5, 1.0), (0.5, 1.5)],  # pix=0.5
    3: [(1.0, 0.0), (1.0, 0.5), (1.0, 1.0), (1.0, 1.5)],  # pix=1.0
    4: [(1.5, 0.0), (1.5, 0.5), (1.5, 1.0), (1.5, 1.5)],  # pix=1.5
}

# Scale-adaptive imgsz for fair comparison across all experiments
SCALE_ADAPTIVE_IMGSZ = {
    '16x_to_4x': 320,   # 256-376px → 320 (consistent with 4x baseline)
    '8x_to_2x':  640,   # ~512px → 640 (match 2x baseline)
    '4x_to_1x':  1280,  # ~1024px → 1280 (match 1x baseline, preserve SR detail!)
}

# SR scale configurations
SR_SCALES = {
    '16x_to_4x': {
        'description': 'SR 16x->4x (~512px)',
        'target_scale': '4x',
        'imgsz': SCALE_ADAPTIVE_IMGSZ['16x_to_4x'],
    },
    '8x_to_2x': {
        'description': 'SR 8x->2x (~1024px)',
        'target_scale': '2x',
        'imgsz': SCALE_ADAPTIVE_IMGSZ['8x_to_2x'],
    },
    '4x_to_1x': {
        'description': 'SR 4x->1x (~2048px)',
        'target_scale': '1x',
        'imgsz': SCALE_ADAPTIVE_IMGSZ['4x_to_1x'],
    },
}


def train_sr_model(
    scale_key,
    lambda_pix,
    lambda_sem,
    seed=42,
    model_name='yolov8n.pt',
    epochs=100,
    imgsz=None,  # Will use scale-adaptive imgsz if None
    batch=16,
    patience=20,
    device=0,
    workers=8,
):
    """Train YOLOv8 on SR dataset with specific parameters."""
    config = SR_SCALES[scale_key]
    description = config['description']

    # Use scale-adaptive imgsz if not specified
    if imgsz is None:
        imgsz = config['imgsz']

    # Data YAML path
    data_yaml = BASE_DIR / f'data_sr_{scale_key}_pix{lambda_pix}_sem{lambda_sem}.yaml'

    # Create experiment name
    if seed == 42:
        exp_name = f'balloon_sr_{scale_key}_pix{lambda_pix}_sem{lambda_sem}'
    else:
        exp_name = f'balloon_sr_{scale_key}_pix{lambda_pix}_sem{lambda_sem}_seed{seed}'

    print("="*70)
    print(f"YOLOv8 Training: SR {scale_key} (pix={lambda_pix}, sem={lambda_sem})")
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

    if not data_yaml.exists():
        print(f"\n❌ Error: Data config not found: {data_yaml}")
        print(f"   Please run prepare_sr_multiparam_yolo.py first")
        return None

    print(f"\nLoading YOLOv8 model: {model_name}")
    model = YOLO(model_name)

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

            # Hyperparameters (same as baseline)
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
        print(f"Training Complete: SR {scale_key} (pix={lambda_pix}, sem={lambda_sem})")
        print("="*70)
        print(f"Results: {results.save_dir}")
        print(f"Best model: {results.save_dir / 'weights' / 'best.pt'}")

        torch.cuda.empty_cache()
        return results

    except Exception as e:
        print(f"\n❌ Training failed for SR {scale_key} (pix={lambda_pix}, sem={lambda_sem}): {e}")
        torch.cuda.empty_cache()
        return None


def main():
    parser = argparse.ArgumentParser(description='Train YOLOv8 on SR Multi-Parameter Datasets')

    # Scale selection
    parser.add_argument('--scale', type=str, default=None,
                        help='Single scale: 16x_to_4x, 8x_to_2x, or 4x_to_1x')
    parser.add_argument('--all-scales', action='store_true',
                        help='Train all three scales')

    # Parameter selection
    parser.add_argument('--pix', type=float, default=None,
                        help='lambda_pix value')
    parser.add_argument('--sem', type=float, default=None,
                        help='lambda_sem value')
    parser.add_argument('--all-params', action='store_true',
                        help='Train all 16 parameter combinations')
    parser.add_argument('--group', type=int, default=None, choices=[1, 2, 3, 4],
                        help='Train one parameter group (1-4, 4 combinations each)')

    # Training parameters
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed (default: 42)')
    parser.add_argument('--random-seed', action='store_true',
                        help='Use random seed')

    parser.add_argument('--model', type=str, default='yolov8n.pt',
                        help='YOLOv8 model')
    parser.add_argument('--epochs', type=int, default=100,
                        help='Training epochs (default: 100)')
    parser.add_argument('--imgsz', type=int, default=640,
                        help='Input image size (default: 640)')
    parser.add_argument('--batch', type=int, default=16,
                        help='Batch size (default: 16)')
    parser.add_argument('--patience', type=int, default=20,
                        help='Early stopping patience (default: 20)')
    parser.add_argument('--device', type=str, default='0',
                        help='GPU device (default: 0)')
    parser.add_argument('--workers', type=int, default=8,
                        help='Data loading workers (default: 8)')

    args = parser.parse_args()

    device = int(args.device) if args.device.isdigit() else args.device

    if args.random_seed:
        import time
        seed = int(time.time() * 1000) % 100000
        print(f"\nUsing random seed: {seed}")
    else:
        seed = args.seed

    # Determine which scales to process
    if args.all_scales:
        scales = ['16x_to_4x', '8x_to_2x', '4x_to_1x']
    elif args.scale:
        if args.scale not in SR_SCALES:
            print(f"Error: Invalid scale '{args.scale}'")
            print(f"Valid options: {list(SR_SCALES.keys())}")
            return
        scales = [args.scale]
    else:
        print("\nUsage:")
        print("  Single combination:")
        print("    python train_sr_multiparam.py --scale 16x_to_4x --pix 1.0 --sem 1.0 --epochs 100")
        print("\n  One group for one scale (4 models):")
        print("    python train_sr_multiparam.py --scale 16x_to_4x --group 1 --epochs 100")
        print("\n  All combinations for one scale (16 models):")
        print("    python train_sr_multiparam.py --scale 16x_to_4x --all-params --epochs 100")
        print("\n  One group for all scales (12 models):")
        print("    python train_sr_multiparam.py --all-scales --group 1 --epochs 100")
        print("\n  All 48 models:")
        print("    python train_sr_multiparam.py --all-scales --all-params --epochs 100")
        print("\nAvailable scales:")
        for key, config in SR_SCALES.items():
            print(f"  {key}: {config['description']}")
        return

    # Determine which parameter combinations to process
    if args.all_params:
        param_combinations = []
        for group_params in PARAM_GROUPS.values():
            param_combinations.extend(group_params)
    elif args.group:
        param_combinations = PARAM_GROUPS[args.group]
    elif args.pix is not None and args.sem is not None:
        param_combinations = [(args.pix, args.sem)]
    else:
        print("\nError: Must specify parameters (--pix and --sem, --all-params, or --group)")
        return

    print("="*70)
    print("YOLOv8 SR Multi-Parameter Model Training")
    print("="*70)
    print(f"Base directory: {BASE_DIR}")
    print(f"Scales:         {scales}")
    print(f"Parameters:     {len(param_combinations)} combinations")
    if len(param_combinations) <= 4:
        for pix, sem in param_combinations:
            print(f"                - pix={pix}, sem={sem}")
    print(f"Total models:   {len(scales) * len(param_combinations)}")
    print(f"Seed:           {seed}")
    print(f"Epochs:         {args.epochs}")
    print(f"Patience:       {args.patience}")
    print("="*70)
    print()

    # Train each scale × parameter combination
    success_count = 0
    total_count = 0
    for scale in scales:
        for lambda_pix, lambda_sem in param_combinations:
            total_count += 1
            print(f"\n{'='*70}")
            print(f"MODEL {total_count}/{len(scales) * len(param_combinations)}")
            print(f"{'='*70}")

            results = train_sr_model(
                scale,
                lambda_pix,
                lambda_sem,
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
            print()

    print("="*70)
    print("COMPLETED!")
    print("="*70)
    print(f"Successfully trained: {success_count}/{total_count} models")


if __name__ == '__main__':
    main()
