"""
Prepare Low-Resolution YOLO Datasets
=====================================
Create YOLO-format datasets for downsampled balloon images.
Creates symlinks to images and copies normalized labels from balloon_yolo.
"""

import argparse
import shutil
from pathlib import Path
from tqdm import tqdm


def prepare_yolo_dataset(base_dir, scale_factor):
    """
    Prepare YOLO dataset for a specific downsampled scale.

    Args:
        base_dir: Base directory containing all datasets
        scale_factor: Scale factor (2, 4, 8, or 16)

    Returns:
        True if successful, False otherwise
    """
    # Paths
    if scale_factor == 4:
        # Special case: existing balloon_lr maps to balloon_lr_4x_yolo
        images_dir = base_dir / 'balloon_lr'
        output_dir = base_dir / 'balloon_lr_yolo'  # Not balloon_lr_4x_yolo
    else:
        images_dir = base_dir / f'balloon_lr_{scale_factor}x'
        output_dir = base_dir / f'balloon_lr_{scale_factor}x_yolo'

    labels_source = base_dir / 'balloon_yolo' / 'labels'

    print("="*70)
    print(f"📦 Preparing YOLO Dataset: 1/{scale_factor}x scale")
    print("="*70)
    print(f"📁 Images source: {images_dir}")
    print(f"📁 Labels source: {labels_source}")
    print(f"📁 Output: {output_dir}")

    # Check if images exist
    if not images_dir.exists():
        print(f"❌ Error: Images directory not found: {images_dir}")
        print(f"   Please run downsample_multiscale.py first")
        return False

    # Check if labels exist
    if not labels_source.exists():
        print(f"❌ Error: Labels directory not found: {labels_source}")
        print(f"   Please run convert_via_to_yolo.py first")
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
        print(f"\n📂 Processing {split} split...")

        src_images = images_dir / split
        src_labels = labels_source / split
        dst_images = output_images / split
        dst_labels = output_labels / split

        if not src_images.exists():
            print(f"   ⚠️  Warning: {src_images} not found, skipping")
            continue

        # Get all PNG images (downsampled images are PNG)
        image_files = sorted(src_images.glob('*.png'))

        print(f"   🖼️  Found {len(image_files)} images")

        # Create symlinks for images
        for img_file in tqdm(image_files, desc=f"   Linking {split} images"):
            dst_path = dst_images / img_file.name

            # Remove existing symlink/file if present
            if dst_path.exists() or dst_path.is_symlink():
                dst_path.unlink()

            # Create relative symlink
            # Calculate relative path from dst to src
            relative_path = Path(os.path.relpath(img_file, dst_path.parent))
            dst_path.symlink_to(relative_path)
            total_images += 1

        # Copy labels
        label_files = sorted(src_labels.glob('*.txt'))
        print(f"   📝 Found {len(label_files)} labels")

        for label_file in tqdm(label_files, desc=f"   Copying {split} labels"):
            dst_path = dst_labels / label_file.name
            shutil.copy2(label_file, dst_path)
            total_labels += 1

    print(f"\n✅ YOLO dataset prepared successfully!")
    print(f"   📊 Total images: {total_images}")
    print(f"   📊 Total labels: {total_labels}")
    print(f"   📁 Output: {output_dir}")

    return True


def main():
    parser = argparse.ArgumentParser(
        description='Prepare YOLO datasets for downsampled balloon images'
    )
    parser.add_argument('--scale', type=int, default=None,
                        help='Single scale factor (2, 4, 8, or 16)')
    parser.add_argument('--scales', type=int, nargs='+', default=None,
                        help='Multiple scale factors (e.g., --scales 2 4 8 16)')
    parser.add_argument('--all', action='store_true',
                        help='Prepare all scales (2, 4, 8, 16)')
    args = parser.parse_args()

    # Base directory
    base_dir = Path(__file__).parent.parent.resolve()

    # Determine which scales to process
    if args.all:
        scale_factors = [2, 4, 8, 16]
    elif args.scales:
        scale_factors = args.scales
    elif args.scale:
        scale_factors = [args.scale]
    else:
        print("❌ Error: Please specify --scale, --scales, or --all")
        print("\nExamples:")
        print("  python prepare_lr_yolo.py --scale 2")
        print("  python prepare_lr_yolo.py --scales 2 8 16")
        print("  python prepare_lr_yolo.py --all")
        return

    print("="*70)
    print("🔧 Prepare Low-Resolution YOLO Datasets")
    print("="*70)
    print(f"📐 Scales: {scale_factors}")
    print(f"📁 Base: {base_dir}")

    # Process each scale
    success_count = 0
    for scale in scale_factors:
        if prepare_yolo_dataset(base_dir, scale):
            success_count += 1
        print()  # Blank line between scales

    # Summary
    print("="*70)
    print("🎉 COMPLETED!")
    print("="*70)
    print(f"✅ Successfully prepared: {success_count}/{len(scale_factors)} datasets")


if __name__ == '__main__':
    # Add import for os (needed for symlink)
    import os
    main()
