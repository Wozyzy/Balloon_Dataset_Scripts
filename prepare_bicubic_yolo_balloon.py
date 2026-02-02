"""
Prepare Bicubic YOLO Datasets
=============================
Create YOLO-format datasets for Bicubic upscaled balloon images.

Usage:
    python prepare_bicubic_yolo_balloon.py --all
    python prepare_bicubic_yolo_balloon.py --scale 16x_to_4x
"""

import argparse
import os
import shutil
from pathlib import Path
from tqdm import tqdm


# Base directory
BASE_DIR = Path(__file__).parent.parent.resolve()

# Bicubic configurations
BICUBIC_CONFIGS = {
    '16x_to_4x': {
        'bicubic_images': BASE_DIR / 'balloon_bicubic_16x_to_4x',
        'labels_source': BASE_DIR / 'balloon_lr_16x_yolo' / 'labels',
        'output': BASE_DIR / 'balloon_bicubic_16x_to_4x_yolo',
        'description': 'Bicubic 16x->4x YOLO dataset',
    },
    '8x_to_2x': {
        'bicubic_images': BASE_DIR / 'balloon_bicubic_8x_to_2x',
        'labels_source': BASE_DIR / 'balloon_lr_8x_yolo' / 'labels',
        'output': BASE_DIR / 'balloon_bicubic_8x_to_2x_yolo',
        'description': 'Bicubic 8x->2x YOLO dataset',
    },
    '4x_to_1x': {
        'bicubic_images': BASE_DIR / 'balloon_bicubic_4x_to_1x',
        'labels_source': BASE_DIR / 'balloon_lr_yolo' / 'labels',
        'output': BASE_DIR / 'balloon_bicubic_4x_to_1x_yolo',
        'description': 'Bicubic 4x->1x YOLO dataset',
    },
}


def prepare_bicubic_yolo_dataset(config_key):
    """Prepare YOLO dataset for Bicubic upscaled images."""
    config = BICUBIC_CONFIGS[config_key]
    bicubic_images_dir = config['bicubic_images']
    labels_source = config['labels_source']
    output_dir = config['output']
    description = config['description']

    print("="*70)
    print(f"Preparing Bicubic YOLO Dataset: {config_key}")
    print("="*70)
    print(f"  Description: {description}")
    print(f"  Images:      {bicubic_images_dir}")
    print(f"  Labels:      {labels_source}")
    print(f"  Output:      {output_dir}")

    # Check if bicubic images exist
    if not bicubic_images_dir.exists():
        print(f"\nError: Bicubic images directory not found: {bicubic_images_dir}")
        print(f"  Please run upscale_bicubic_balloon.py first")
        return False

    # Check if labels exist
    if not labels_source.exists():
        print(f"\nError: Labels directory not found: {labels_source}")
        return False

    # Create output structure
    output_images = output_dir / 'images'
    output_labels = output_dir / 'labels'

    for split in ['train', 'val']:
        (output_images / split).mkdir(parents=True, exist_ok=True)
        (output_labels / split).mkdir(parents=True, exist_ok=True)

    total_images = 0
    total_labels = 0

    # Process train and val splits
    for split in ['train', 'val']:
        print(f"\n  Processing {split} split...")

        src_images = bicubic_images_dir / split
        src_labels = labels_source / split
        dst_images = output_images / split
        dst_labels = output_labels / split

        if not src_images.exists():
            print(f"    Warning: {src_images} not found, skipping")
            continue

        # Get all PNG images
        image_files = sorted(src_images.glob('*.png'))

        print(f"    Found {len(image_files)} Bicubic images")

        # Create symlinks for images
        for img_file in tqdm(image_files, desc=f"    Linking {split} images"):
            dst_path = dst_images / img_file.name

            if dst_path.exists() or dst_path.is_symlink():
                dst_path.unlink()

            relative_path = Path(os.path.relpath(img_file, dst_path.parent))
            dst_path.symlink_to(relative_path)
            total_images += 1

        # Copy labels
        label_files = sorted(src_labels.glob('*.txt'))
        print(f"    Found {len(label_files)} labels")

        for label_file in tqdm(label_files, desc=f"    Copying {split} labels"):
            dst_path = dst_labels / label_file.name
            shutil.copy2(label_file, dst_path)
            total_labels += 1

    print(f"\nBicubic YOLO dataset prepared successfully!")
    print(f"  Total images: {total_images}")
    print(f"  Total labels: {total_labels}")
    print(f"  Output: {output_dir}")

    return True


def main():
    parser = argparse.ArgumentParser(
        description='Prepare YOLO datasets for Bicubic upscaled balloon images'
    )
    parser.add_argument('--scale', type=str, default=None,
                        help='Single scale: 16x_to_4x, 8x_to_2x, or 4x_to_1x')
    parser.add_argument('--all', action='store_true',
                        help='Prepare all three Bicubic YOLO datasets')
    args = parser.parse_args()

    print("="*70)
    print("Prepare Bicubic YOLO Datasets")
    print("="*70)
    print(f"  Base directory: {BASE_DIR}")

    # Determine which scales to process
    if args.all:
        scales = ['16x_to_4x', '8x_to_2x', '4x_to_1x']
    elif args.scale:
        if args.scale not in BICUBIC_CONFIGS:
            print(f"\nError: Invalid scale '{args.scale}'")
            print(f"Valid options: {list(BICUBIC_CONFIGS.keys())}")
            return
        scales = [args.scale]
    else:
        print("\nUsage:")
        print("  python prepare_bicubic_yolo_balloon.py --all")
        print("  python prepare_bicubic_yolo_balloon.py --scale 16x_to_4x")
        return

    print(f"\nProcessing scales: {scales}")

    success_count = 0
    for scale in scales:
        if prepare_bicubic_yolo_dataset(scale):
            success_count += 1
        print()

    print("="*70)
    print("COMPLETED!")
    print("="*70)
    print(f"Successfully prepared: {success_count}/{len(scales)} datasets")


if __name__ == '__main__':
    main()
