"""
Prepare SR Datasets for YOLO Training
======================================
Convert PiSA-SR super-resolution datasets to YOLO format.
Creates directory structure and symlinks for all 16 SR variants.

Usage:
    python prepare_sr_yolo.py              # Prepare all available SR variants
    python prepare_sr_yolo.py --pix 1.0 --sem 1.0  # Prepare specific variant
    python prepare_sr_yolo.py --group 1    # Prepare Group 1 (pix=0.0)
"""

import os
import argparse
from pathlib import Path
import shutil


# Paths (relative to script location)
BASE_DIR = Path(__file__).parent.parent.resolve()
SR_DIR = BASE_DIR / 'balloon_sr'
SR_YOLO_DIR = BASE_DIR / 'balloon_sr_yolo'
BASELINE_LABELS = BASE_DIR / 'balloon_yolo' / 'labels'


# 16 parameter combinations
PARAM_GROUPS = {
    1: [(0.0, 0.0), (0.0, 0.5), (0.0, 1.0), (0.0, 1.5)],  # pix=0.0
    2: [(0.5, 0.0), (0.5, 0.5), (0.5, 1.0), (0.5, 1.5)],  # pix=0.5
    3: [(1.0, 0.0), (1.0, 0.5), (1.0, 1.0), (1.0, 1.5)],  # pix=1.0
    4: [(1.5, 0.0), (1.5, 0.5), (1.5, 1.0), (1.5, 1.5)],  # pix=1.5
}


def prepare_sr_variant(pix, sem):
    """
    Prepare a single SR variant for YOLO training.

    Args:
        pix: lambda_pix value
        sem: lambda_sem value

    Returns:
        True if successful, False otherwise
    """
    variant_name = f'pix{pix}_sem{sem}'
    sr_images_dir = SR_DIR / variant_name
    output_dir = SR_YOLO_DIR / variant_name

    print(f"\n{'='*70}")
    print(f"Preparing: {variant_name}")
    print(f"{'='*70}")

    # Check if SR images exist
    if not sr_images_dir.exists():
        print(f"⚠️ SR images not found: {sr_images_dir}")
        print(f"   Skipping {variant_name}...")
        return False

    # Check if train and val directories exist
    sr_train = sr_images_dir / 'train'
    sr_val = sr_images_dir / 'val'

    if not sr_train.exists() or not sr_val.exists():
        print(f"⚠️ Missing train/val directories in {sr_images_dir}")
        return False

    # Count images
    train_images = list(sr_train.glob('*.png'))
    val_images = list(sr_val.glob('*.png'))

    if len(train_images) == 0 and len(val_images) == 0:
        print(f"⚠️ No PNG images found in {sr_images_dir}")
        return False

    print(f"   SR Images: {len(train_images)} train, {len(val_images)} val")

    # Create output directory structure
    output_images_train = output_dir / 'images' / 'train'
    output_images_val = output_dir / 'images' / 'val'
    output_labels_train = output_dir / 'labels' / 'train'
    output_labels_val = output_dir / 'labels' / 'val'

    output_images_train.mkdir(parents=True, exist_ok=True)
    output_images_val.mkdir(parents=True, exist_ok=True)
    output_labels_train.mkdir(parents=True, exist_ok=True)
    output_labels_val.mkdir(parents=True, exist_ok=True)

    # Create symlinks for images (or copy if symlink fails)
    for split, src_dir, dst_dir in [
        ('train', sr_train, output_images_train),
        ('val', sr_val, output_images_val)
    ]:
        # Remove existing symlinks/files
        for item in dst_dir.glob('*'):
            if item.is_symlink():
                item.unlink()
            elif item.is_file():
                item.unlink()

        # Create new symlinks
        image_files = list(src_dir.glob('*.png'))
        for img_file in image_files:
            dst_file = dst_dir / img_file.name

            try:
                dst_file.symlink_to(img_file.resolve())
            except OSError:
                # If symlink fails, copy the file
                shutil.copy2(img_file, dst_file)

    print(f"   ✓ Images linked: {output_dir / 'images'}")

    # Create symlinks for labels (shared from baseline)
    for split, src_labels, dst_labels in [
        ('train', BASELINE_LABELS / 'train', output_labels_train),
        ('val', BASELINE_LABELS / 'val', output_labels_val)
    ]:
        # Remove existing symlinks/files
        for item in dst_labels.glob('*'):
            if item.is_symlink():
                item.unlink()
            elif item.is_file():
                item.unlink()

        # Create symlinks for each label file
        label_files = list(src_labels.glob('*.txt'))
        for label_file in label_files:
            dst_file = dst_labels / label_file.name

            try:
                dst_file.symlink_to(label_file.resolve())
            except OSError:
                # If symlink fails, copy the file
                shutil.copy2(label_file, dst_file)

    print(f"   ✓ Labels linked: {output_dir / 'labels'}")

    # Create data.yaml for this variant (using relative path)
    yaml_path = BASE_DIR / f'data_sr_{variant_name}.yaml'
    yaml_content = f"""# Balloon SR Dataset Configuration for YOLOv8
# ===========================================
# Super-Resolution variant: {variant_name}
# PiSA-SR parameters: lambda_pix={pix}, lambda_sem={sem}
# 74 total images: 61 train, 13 val
# 305 balloon annotations (255 train, 50 val)

path: ./balloon_sr_yolo/{variant_name}
train: images/train
val: images/val

# Classes
names:
  0: balloon

# Number of classes
nc: 1
"""

    with open(yaml_path, 'w') as f:
        f.write(yaml_content)

    print(f"   ✓ Config created: {yaml_path.name}")
    print(f"   ✅ {variant_name} ready for training!")

    return True


def prepare_group(group_id):
    """
    Prepare all SR variants in a group.

    Args:
        group_id: Group number (1-4)

    Returns:
        Number of successfully prepared variants
    """
    if group_id not in PARAM_GROUPS:
        print(f"❌ Invalid group ID: {group_id}. Valid: 1, 2, 3, 4")
        return 0

    configs = PARAM_GROUPS[group_id]

    print("="*70)
    print(f"Preparing Group {group_id}: {len(configs)} configurations")
    print("="*70)

    success_count = 0
    for pix, sem in configs:
        if prepare_sr_variant(pix, sem):
            success_count += 1

    return success_count


def prepare_all():
    """
    Prepare all available SR variants.

    Returns:
        Number of successfully prepared variants
    """
    print("="*70)
    print("Preparing All SR Variants")
    print("="*70)

    all_configs = []
    for group_configs in PARAM_GROUPS.values():
        all_configs.extend(group_configs)

    success_count = 0
    for pix, sem in all_configs:
        if prepare_sr_variant(pix, sem):
            success_count += 1

    return success_count


def main():
    parser = argparse.ArgumentParser(description='Prepare SR Datasets for YOLO Training')

    # Single variant
    parser.add_argument('--pix', type=float, default=None, help='lambda_pix value')
    parser.add_argument('--sem', type=float, default=None, help='lambda_sem value')

    # Group
    parser.add_argument('--group', type=int, default=None,
                        help='Parameter group (1-4)')

    # All variants
    parser.add_argument('--all', action='store_true',
                        help='Prepare all available SR variants')

    args = parser.parse_args()

    print("="*70)
    print("SR Dataset Preparation for YOLO Training")
    print("="*70)
    print(f"SR Images:    {SR_DIR}")
    print(f"Output:       {SR_YOLO_DIR}")
    print(f"Base Labels:  {BASELINE_LABELS}")
    print("="*70)

    # Check if baseline labels exist
    if not BASELINE_LABELS.exists():
        print("\n❌ ERROR: Baseline labels not found!")
        print(f"   Please run convert_via_to_yolo.py first to generate labels.")
        return

    train_labels = list((BASELINE_LABELS / 'train').glob('*.txt'))
    val_labels = list((BASELINE_LABELS / 'val').glob('*.txt'))
    print(f"\n📦 Baseline labels: {len(train_labels)} train, {len(val_labels)} val")

    # Prepare datasets
    success_count = 0

    if args.all:
        # Prepare all variants
        success_count = prepare_all()

    elif args.group is not None:
        # Prepare specific group
        success_count = prepare_group(args.group)

    elif args.pix is not None and args.sem is not None:
        # Prepare single variant
        if prepare_sr_variant(args.pix, args.sem):
            success_count = 1

    else:
        # Default: prepare all available variants
        print("\n💡 No specific variant specified, preparing all available...")
        success_count = prepare_all()

    # Summary
    print("\n" + "="*70)
    print("Summary")
    print("="*70)
    print(f"✅ Successfully prepared: {success_count} SR variants")
    print(f"\n📂 Output structure:")
    print(f"   {SR_YOLO_DIR}/")

    # List prepared variants
    if SR_YOLO_DIR.exists():
        variants = sorted([d.name for d in SR_YOLO_DIR.iterdir() if d.is_dir()])
        for variant in variants:
            yaml_file = BASE_DIR / f'data_sr_{variant}.yaml'
            status = '✓' if yaml_file.exists() else '✗'
            print(f"   {status} {variant}/")

    print(f"\n🎯 Next steps:")
    print(f"   1. Train baseline: python scripts/train_yolo_baseline.py")
    print(f"   2. Train SR variants: python scripts/train_yolo_sr.py --group 1")
    print(f"   3. Evaluate: python scripts/evaluate_models.py")


if __name__ == '__main__':
    main()
