"""
Prepare SR YOLO Datasets
========================
Create YOLO-format datasets for SR upscaled balloon images.
Creates symlinks to images and copies labels from source LR datasets.

Usage:
    python prepare_sr_yolo_balloon.py --all
    python prepare_sr_yolo_balloon.py --scale 16x_to_4x
"""

import argparse
import os
import shutil
from pathlib import Path
from tqdm import tqdm


# Base directory
BASE_DIR = Path(__file__).parent.parent.resolve()

# SR configurations: scale -> (sr_images_dir, labels_source_dir, output_yolo_dir)
SR_CONFIGS = {
    '16x_to_4x': {
        'sr_images': BASE_DIR / 'balloon_sr_16x_to_4x',
        'labels_source': BASE_DIR / 'balloon_lr_16x_yolo' / 'labels',
        'output': BASE_DIR / 'balloon_sr_16x_to_4x_yolo',
        'description': 'SR 16x->4x YOLO dataset',
    },
    '8x_to_2x': {
        'sr_images': BASE_DIR / 'balloon_sr_8x_to_2x',
        'labels_source': BASE_DIR / 'balloon_lr_8x_yolo' / 'labels',
        'output': BASE_DIR / 'balloon_sr_8x_to_2x_yolo',
        'description': 'SR 8x->2x YOLO dataset',
    },
    '4x_to_1x': {
        'sr_images': BASE_DIR / 'balloon_sr_4x_to_1x',
        'labels_source': BASE_DIR / 'balloon_lr_yolo' / 'labels',  # 4x is in balloon_lr_yolo
        'output': BASE_DIR / 'balloon_sr_4x_to_1x_yolo',
        'description': 'SR 4x->1x YOLO dataset',
    },
}


def prepare_sr_yolo_dataset(config_key):
    """
    Prepare YOLO dataset for SR upscaled images.

    Args:
        config_key: Key from SR_CONFIGS (e.g., '16x_to_4x')

    Returns:
        True if successful, False otherwise
    """
    config = SR_CONFIGS[config_key]
    sr_images_dir = config['sr_images']
    labels_source = config['labels_source']
    output_dir = config['output']
    description = config['description']

    print("="*70)
    print(f"Preparing SR YOLO Dataset: {config_key}")
    print("="*70)
    print(f"  Description: {description}")
    print(f"  SR Images:   {sr_images_dir}")
    print(f"  Labels:      {labels_source}")
    print(f"  Output:      {output_dir}")

    # Check if SR images exist
    if not sr_images_dir.exists():
        print(f"\nError: SR images directory not found: {sr_images_dir}")
        print(f"  Please run upscale_sr_balloon.py first")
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

        src_images = sr_images_dir / split
        src_labels = labels_source / split
        dst_images = output_images / split
        dst_labels = output_labels / split

        if not src_images.exists():
            print(f"    Warning: {src_images} not found, skipping")
            continue

        # Get all PNG images
        image_files = sorted(src_images.glob('*.png'))

        print(f"    Found {len(image_files)} SR images")

        # Create symlinks for images
        for img_file in tqdm(image_files, desc=f"    Linking {split} images"):
            dst_path = dst_images / img_file.name

            # Remove existing symlink/file if present
            if dst_path.exists() or dst_path.is_symlink():
                dst_path.unlink()

            # Create relative symlink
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

    print(f"\nSR YOLO dataset prepared successfully!")
    print(f"  Total images: {total_images}")
    print(f"  Total labels: {total_labels}")
    print(f"  Output: {output_dir}")

    return True


def main():
    parser = argparse.ArgumentParser(
        description='Prepare YOLO datasets for SR upscaled balloon images'
    )
    parser.add_argument('--scale', type=str, default=None,
                        help='Single scale: 16x_to_4x, 8x_to_2x, or 4x_to_1x')
    parser.add_argument('--all', action='store_true',
                        help='Prepare all three SR YOLO datasets')
    args = parser.parse_args()

    print("="*70)
    print("Prepare SR YOLO Datasets")
    print("="*70)
    print(f"  Base directory: {BASE_DIR}")

    # Determine which scales to process
    if args.all:
        scales = ['16x_to_4x', '8x_to_2x', '4x_to_1x']
    elif args.scale:
        if args.scale not in SR_CONFIGS:
            print(f"\nError: Invalid scale '{args.scale}'")
            print(f"Valid options: {list(SR_CONFIGS.keys())}")
            return
        scales = [args.scale]
    else:
        print("\nUsage:")
        print("  python prepare_sr_yolo_balloon.py --all")
        print("  python prepare_sr_yolo_balloon.py --scale 16x_to_4x")
        print("\nAvailable scales:")
        for key, config in SR_CONFIGS.items():
            print(f"  {key}: {config['description']}")
        return

    print(f"\nProcessing scales: {scales}")

    # Process each scale
    success_count = 0
    for scale in scales:
        if prepare_sr_yolo_dataset(scale):
            success_count += 1
        print()  # Blank line between scales

    # Summary
    print("="*70)
    print("COMPLETED!")
    print("="*70)
    print(f"Successfully prepared: {success_count}/{len(scales)} datasets")


if __name__ == '__main__':
    main()
