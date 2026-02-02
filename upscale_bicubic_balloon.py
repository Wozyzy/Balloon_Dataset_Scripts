"""
Bicubic Balloon Dataset Upscaling Script
=========================================
Upscale low-resolution balloon images by 4x using simple Bicubic interpolation.
This serves as a baseline comparison for PISA-SR.

Input datasets:
- balloon_lr_16x_yolo (128px) -> balloon_bicubic_16x_to_4x (512px)
- balloon_lr_8x_yolo (256px) -> balloon_bicubic_8x_to_2x (1024px)
- balloon_lr_4x_yolo (512px) -> balloon_bicubic_4x_to_1x (2048px)

Usage:
    python upscale_bicubic_balloon.py --all
    python upscale_bicubic_balloon.py --scale 16x_to_4x
"""

import argparse
from pathlib import Path
from PIL import Image
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed


# Base paths
BASE_DIR = Path('/home/nekodu-01/Interns-Comfy-Trials/ikuru/balloon_dataset')

# Bicubic configurations
BICUBIC_CONFIGS = {
    '16x_to_4x': {
        'input_dir': BASE_DIR / 'balloon_lr_16x_yolo',
        'output_dir': BASE_DIR / 'balloon_bicubic_16x_to_4x',
        'description': '16x downsampled -> 4x resolution (~128px -> ~512px)',
    },
    '8x_to_2x': {
        'input_dir': BASE_DIR / 'balloon_lr_8x_yolo',
        'output_dir': BASE_DIR / 'balloon_bicubic_8x_to_2x',
        'description': '8x downsampled -> 2x resolution (~256px -> ~1024px)',
    },
    '4x_to_1x': {
        'input_dir': BASE_DIR / 'balloon_lr_yolo',  # Note: balloon_lr_yolo is 4x
        'output_dir': BASE_DIR / 'balloon_bicubic_4x_to_1x',
        'description': '4x downsampled -> 1x resolution (~512px -> ~2048px)',
    },
}


def upscale_image(args):
    """Upscale a single image by 4x using Bicubic interpolation."""
    img_path, output_path, scale_factor = args

    try:
        # Follow symlinks to get actual image
        real_path = img_path.resolve()
        img = Image.open(real_path).convert('RGB')

        # Calculate new dimensions (4x upscale)
        new_width = img.width * scale_factor
        new_height = img.height * scale_factor

        # Upscale using BICUBIC interpolation
        img_upscaled = img.resize((new_width, new_height), resample=Image.Resampling.BICUBIC)

        # Ensure output directory exists
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Save as PNG
        img_upscaled.save(output_path, format='PNG', optimize=True)

        return True, img_path.name
    except Exception as e:
        return False, f"{img_path.name}: {e}"


def process_split(input_dir, output_dir, split, scale_factor=4, force=False):
    """Process a dataset split (train/val)."""
    input_split = input_dir / 'images' / split
    output_split = output_dir / split

    if not input_split.exists():
        print(f"  Warning: {input_split} not found, skipping...")
        return 0, 0

    # Get all image files
    image_files = list(input_split.glob('*.png'))
    if not image_files:
        image_files = list(input_split.glob('*.jpg'))

    print(f"\n  {split}: {len(image_files)} images")
    print(f"    Input:  {input_split}")
    print(f"    Output: {output_split}")

    # Prepare arguments for parallel processing
    tasks = []
    for img_path in image_files:
        output_path = output_split / img_path.with_suffix('.png').name
        if not output_path.exists() or force:  # Skip if already exists (unless force)
            tasks.append((img_path, output_path, scale_factor))

    skipped = len(image_files) - len(tasks)
    success = 0

    # Process in parallel
    if tasks:
        with ThreadPoolExecutor(max_workers=8) as executor:
            futures = {executor.submit(upscale_image, task): task for task in tasks}

            for future in tqdm(as_completed(futures), total=len(tasks), desc=f"    {split} Bicubic"):
                result, info = future.result()
                if result:
                    success += 1
                else:
                    print(f"\n    Error: {info}")

    return success, skipped


def upscale_dataset(config_key, output_base=None, force=False):
    """Upscale a single configuration using Bicubic interpolation."""
    config = BICUBIC_CONFIGS[config_key]
    input_dir = config['input_dir']
    
    # Use custom output directory if provided
    if output_base:
        output_dir = output_base / f'balloon_bicubic_{config_key}'
    else:
        output_dir = config['output_dir']
    
    description = config['description']

    print("="*70)
    print(f"Bicubic Upscaling: {config_key}")
    print("="*70)
    print(f"  Description: {description}")
    print(f"  Input:  {input_dir}")
    print(f"  Output: {output_dir}")
    print(f"  Method: BICUBIC interpolation (4x)")
    print(f"  Force: {force}")

    # Check if input exists
    if not input_dir.exists():
        print(f"\nError: Input directory not found: {input_dir}")
        return False

    total_success = 0
    total_skipped = 0

    # Process train and val splits
    for split in ['train', 'val']:
        success, skipped = process_split(input_dir, output_dir, split, scale_factor=4, force=force)
        total_success += success
        total_skipped += skipped

    print(f"\n{config_key} completed!")
    print(f"  Processed: {total_success}, Skipped: {total_skipped}")

    return True


def main():
    parser = argparse.ArgumentParser(description='Bicubic Balloon Dataset Upscaling')

    parser.add_argument('--scale', type=str, default=None,
                        help='Single scale: 16x_to_4x, 8x_to_2x, or 4x_to_1x')
    parser.add_argument('--all', action='store_true',
                        help='Process all three scales')
    parser.add_argument('--output-dir', type=str, default=None,
                        help='Custom output directory')
    parser.add_argument('--force', action='store_true',
                        help='Force regeneration of existing files')

    args = parser.parse_args()
    
    output_base = Path(args.output_dir) if args.output_dir else None

    print("="*70)
    print("Bicubic Balloon Dataset Upscaling (4x)")
    print("="*70)
    print(f"  Base directory: {BASE_DIR}")
    print(f"  Method: PIL BICUBIC interpolation")
    print("="*70)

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
        print("  python upscale_bicubic_balloon.py --all")
        print("  python upscale_bicubic_balloon.py --scale 16x_to_4x")
        print("\nAvailable scales:")
        for key, config in BICUBIC_CONFIGS.items():
            print(f"  {key}: {config['description']}")
        return

    print(f"\nProcessing scales: {scales}")

    # Process each scale
    success_count = 0
    for scale in scales:
        if upscale_dataset(scale, output_base=output_base, force=args.force):
            success_count += 1
        print()

    print("="*70)
    print("COMPLETED!")
    print("="*70)
    print(f"Successfully processed: {success_count}/{len(scales)} datasets")


if __name__ == '__main__':
    main()
