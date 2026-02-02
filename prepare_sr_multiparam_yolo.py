"""
Prepare SR Multi-Parameter YOLO Datasets
=========================================
Create 48 YOLO-format datasets from PiSA-SR upscaled images with different
(lambda_pix, lambda_sem) combinations.

For each SR upscaled dataset (balloon_sr_{scale}_pix{pix}_sem{sem}/):
- Create balloon_sr_{scale}_pix{pix}_sem{sem}_yolo/ directory structure
- Symlink images from SR dataset to images/train and images/val
- Copy labels from corresponding LR dataset
- Generate data_{scale}_pix{pix}_sem{sem}.yaml config file

Usage:
    # Single combination
    python prepare_sr_multiparam_yolo.py --scale 16x_to_4x --pix 1.0 --sem 1.0

    # All combinations for one scale (16 datasets)
    python prepare_sr_multiparam_yolo.py --scale 16x_to_4x --all-params

    # One group for one scale (4 datasets)
    python prepare_sr_multiparam_yolo.py --scale 16x_to_4x --group 1

    # All combinations for all scales (48 datasets)
    python prepare_sr_multiparam_yolo.py --all-scales --all-params

    # One group for all scales (12 datasets)
    python prepare_sr_multiparam_yolo.py --all-scales --group 1
"""

import os
import argparse
from pathlib import Path
import shutil


# Base paths
BASE_DIR = Path(__file__).parent.parent.resolve()

# Parameter groups (16 combinations total)
PARAM_GROUPS = {
    1: [(0.0, 0.0), (0.0, 0.5), (0.0, 1.0), (0.0, 1.5)],  # pix=0.0
    2: [(0.5, 0.0), (0.5, 0.5), (0.5, 1.0), (0.5, 1.5)],  # pix=0.5
    3: [(1.0, 0.0), (1.0, 0.5), (1.0, 1.0), (1.0, 1.5)],  # pix=1.0
    4: [(1.5, 0.0), (1.5, 0.5), (1.5, 1.0), (1.5, 1.5)],  # pix=1.5
}

# SR scale configurations
SR_SCALES = {
    '16x_to_4x': {
        'lr_source': 'balloon_lr_16x_yolo',  # Source for labels
        'description': '16x downsampled -> 4x resolution (~512px)',
    },
    '8x_to_2x': {
        'lr_source': 'balloon_lr_8x_yolo',
        'description': '8x downsampled -> 2x resolution (~1024px)',
    },
    '4x_to_1x': {
        'lr_source': 'balloon_lr_yolo',  # Note: balloon_lr_yolo is 4x
        'description': '4x downsampled -> 1x resolution (~2048px)',
    },
}

# YAML template for data configs
YAML_TEMPLATE = """# Balloon Dataset Configuration for YOLOv8
# PiSA-SR Upscaled: {scale_name}
# Lambda (pix, sem): ({lambda_pix}, {lambda_sem})
# Resolution: {resolution}

path: ./balloon_sr_{scale_name}_pix{lambda_pix}_sem{lambda_sem}_yolo
train: images/train
val: images/val

# Classes
names:
  0: balloon

# Number of classes
nc: 1
"""


def prepare_yolo_dataset(scale_key, lambda_pix, lambda_sem):
    """Prepare a single YOLO dataset from SR upscaled images"""
    config = SR_SCALES[scale_key]
    lr_source = config['lr_source']
    description = config['description']

    # Paths
    sr_dir = BASE_DIR / f'balloon_sr_{scale_key}_pix{lambda_pix}_sem{lambda_sem}'
    yolo_dir = BASE_DIR / f'balloon_sr_{scale_key}_pix{lambda_pix}_sem{lambda_sem}_yolo'
    lr_yolo_dir = BASE_DIR / lr_source

    print("="*70)
    print(f"Preparing YOLO Dataset: {scale_key} (pix={lambda_pix}, sem={lambda_sem})")
    print("="*70)
    print(f"  Description: {description}")
    print(f"  SR images:   {sr_dir}")
    print(f"  LR labels:   {lr_yolo_dir}")
    print(f"  Output:      {yolo_dir}")

    # Check if SR images exist
    if not sr_dir.exists():
        print(f"\n❌ Error: SR directory not found: {sr_dir}")
        print(f"   Please run upscale_sr_balloon.py first")
        return False

    # Check if LR labels exist
    if not lr_yolo_dir.exists():
        print(f"\n❌ Error: LR YOLO directory not found: {lr_yolo_dir}")
        return False

    # Create YOLO directory structure
    for split in ['train', 'val']:
        (yolo_dir / 'images' / split).mkdir(parents=True, exist_ok=True)
        (yolo_dir / 'labels' / split).mkdir(parents=True, exist_ok=True)

    total_images = 0
    total_labels = 0

    # Process train and val splits
    for split in ['train', 'val']:
        sr_split_dir = sr_dir / split
        yolo_images_dir = yolo_dir / 'images' / split
        yolo_labels_dir = yolo_dir / 'labels' / split
        lr_labels_dir = lr_yolo_dir / 'labels' / split

        if not sr_split_dir.exists():
            print(f"\n⚠️  Warning: {sr_split_dir} not found, skipping {split}...")
            continue

        # Get SR images
        sr_images = list(sr_split_dir.glob('*.png'))
        if not sr_images:
            sr_images = list(sr_split_dir.glob('*.jpg'))

        print(f"\n  {split}: {len(sr_images)} images")

        # Create symlinks for images and copy labels
        for sr_img in sr_images:
            # Symlink image
            yolo_img_link = yolo_images_dir / sr_img.name
            if yolo_img_link.exists() or yolo_img_link.is_symlink():
                yolo_img_link.unlink()
            yolo_img_link.symlink_to(sr_img.resolve())
            total_images += 1

            # Copy label
            label_name = sr_img.stem + '.txt'
            lr_label = lr_labels_dir / label_name
            yolo_label = yolo_labels_dir / label_name

            if lr_label.exists():
                shutil.copy2(lr_label, yolo_label)
                total_labels += 1
            else:
                print(f"    ⚠️  Warning: Label not found for {sr_img.name}")

    print(f"\n✅ Dataset prepared!")
    print(f"   Images symlinked: {total_images}")
    print(f"   Labels copied: {total_labels}")

    # Create data YAML file
    yaml_path = BASE_DIR / f'data_sr_{scale_key}_pix{lambda_pix}_sem{lambda_sem}.yaml'
    yaml_content = YAML_TEMPLATE.format(
        scale_name=scale_key,
        lambda_pix=lambda_pix,
        lambda_sem=lambda_sem,
        resolution=description.split('(')[-1].strip(')'),
    )

    yaml_path.write_text(yaml_content)
    print(f"   YAML config: {yaml_path.name}")

    return True


def main():
    parser = argparse.ArgumentParser(description='Prepare SR Multi-Parameter YOLO Datasets')

    # Scale selection
    parser.add_argument('--scale', type=str, default=None,
                        help='Single scale: 16x_to_4x, 8x_to_2x, or 4x_to_1x')
    parser.add_argument('--all-scales', action='store_true',
                        help='Process all three scales')

    # Parameter selection
    parser.add_argument('--pix', type=float, default=None,
                        help='lambda_pix value')
    parser.add_argument('--sem', type=float, default=None,
                        help='lambda_sem value')
    parser.add_argument('--all-params', action='store_true',
                        help='Process all 16 parameter combinations')
    parser.add_argument('--group', type=int, default=None, choices=[1, 2, 3, 4],
                        help='Process one parameter group (1-4, 4 combinations each)')

    args = parser.parse_args()

    # Determine which scales to process
    if args.all_scales:
        scales = ['16x_to_4x', '8x_to_2x', '4x_to_1x']
    elif args.scale:
        if args.scale not in SR_SCALES:
            print(f"\nError: Invalid scale '{args.scale}'")
            print(f"Valid options: {list(SR_SCALES.keys())}")
            return
        scales = [args.scale]
    else:
        print("\nUsage:")
        print("  Single combination:")
        print("    python prepare_sr_multiparam_yolo.py --scale 16x_to_4x --pix 1.0 --sem 1.0")
        print("\n  All combinations for one scale (16 datasets):")
        print("    python prepare_sr_multiparam_yolo.py --scale 16x_to_4x --all-params")
        print("\n  One group for one scale (4 datasets):")
        print("    python prepare_sr_multiparam_yolo.py --scale 16x_to_4x --group 1")
        print("\n  All combinations for all scales (48 datasets):")
        print("    python prepare_sr_multiparam_yolo.py --all-scales --all-params")
        print("\n  One group for all scales (12 datasets):")
        print("    python prepare_sr_multiparam_yolo.py --all-scales --group 1")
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
    print("Prepare SR Multi-Parameter YOLO Datasets")
    print("="*70)
    print(f"  Base directory: {BASE_DIR}")
    print(f"  Scales: {scales}")
    print(f"  Parameter combinations: {len(param_combinations)}")
    if len(param_combinations) <= 4:
        for pix, sem in param_combinations:
            print(f"    - pix={pix}, sem={sem}")
    else:
        print(f"    - Processing {len(param_combinations)} combinations")
    print(f"  Total datasets: {len(scales) * len(param_combinations)}")
    print("="*70)

    # Process each scale × parameter combination
    success_count = 0
    total_count = 0
    for scale in scales:
        for lambda_pix, lambda_sem in param_combinations:
            total_count += 1
            print(f"\n[{total_count}/{len(scales) * len(param_combinations)}]")
            if prepare_yolo_dataset(scale, lambda_pix, lambda_sem):
                success_count += 1
            print()

    print("="*70)
    print("COMPLETED!")
    print("="*70)
    print(f"Successfully prepared: {success_count}/{total_count} datasets")


if __name__ == '__main__':
    main()
