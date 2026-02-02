"""
Multi-Scale Balloon Dataset Downsampling Script
================================================
Downsample balloon images at multiple scale factors (2x, 8x, 16x)
Based on downsample_4x.py with support for arbitrary scale factors
"""

import os
import argparse
from pathlib import Path
from PIL import Image
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
import multiprocessing


def downsample_image(args):
    src_path, dst_path, scale_factor = args
    try:
        dst_path_png = dst_path 
        if dst_path_png.exists():
            return True, f"{src_path.name} (skipped)"

        with Image.open(src_path) as img:
            img = img.convert("RGB")
            new_width = max(1, round(img.width / scale_factor))
            new_height = max(1, round(img.height / scale_factor))
            img_resized = img.resize((new_width, new_height), resample=Image.Resampling.BICUBIC)

        dst_path_png.parent.mkdir(parents=True, exist_ok=True)
        img_resized.save(dst_path_png, format="PNG", optimize=True)
        return True, src_path.name
    except Exception as e:
        return False, f"{src_path.name}: {str(e)}"


def process_folder(src_folder, dst_folder, scale_factor=4, num_workers=None):
    """Process all images in a folder"""
    src_folder = Path(src_folder)
    dst_folder = Path(dst_folder)

    # Supported extensions
    extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}

    # Image list
    image_files = sorted([f for f in src_folder.iterdir() if f.suffix.lower() in extensions])

    print(f"📁 Source: {src_folder}")
    print(f"📁 Target: {dst_folder}")
    print(f"🖼️  Total images: {len(image_files)}")
    print(f"📐 Scale: 1/{scale_factor}x (bicubic)")

    # Prepare tasks (without extension, .png added in downsample_image)
    tasks = []
    for img_path in image_files:
        dst_path = dst_folder / f"{img_path.stem}.png"   
        tasks.append((img_path, dst_path, scale_factor))

    # Parallel processing
    if num_workers is None:
        num_workers = min(multiprocessing.cpu_count(), 16)

    print(f"⚙️  Workers: {num_workers}")

    success_count = 0
    error_count = 0
    errors = []

    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        futures = {executor.submit(downsample_image, task): task for task in tasks}

        for future in tqdm(as_completed(futures), total=len(tasks), desc="Processing"):
            success, result = future.result()
            if success:
                success_count += 1
            else:
                error_count += 1
                errors.append(result)

    print(f"\n✅ Success: {success_count}")
    if error_count > 0:
        print(f"❌ Errors: {error_count}")
        for err in errors[:5]:
            print(f"   - {err}")

    return success_count, error_count


def process_scale(base_dir, scale_factor, num_workers, train_only, val_only, output_base_dir=None):
    """Process a specific scale factor"""
    images_dir = base_dir / 'balloon'

    # Use custom output directory if provided, otherwise use default
    if output_base_dir:
        output_dir = output_base_dir / f'balloon_lr_{scale_factor}x'
    else:
        output_dir = base_dir / f'balloon_lr_{scale_factor}x'

    print("\n" + "="*70)
    print(f"🔽 Downsampling at 1/{scale_factor}x scale")
    print("="*70)

    total_success = 0
    total_errors = 0

    # Train
    if not val_only:
        print("\n" + "="*70)
        print("📦 Processing: train")
        print("="*70)

        train_src = images_dir / 'train'
        train_dst = output_dir / 'train'

        success, errors = process_folder(
            train_src, train_dst,
            scale_factor=scale_factor,
            num_workers=num_workers
        )
        total_success += success
        total_errors += errors

    # Val
    if not train_only:
        print("\n" + "="*70)
        print("📦 Processing: val")
        print("="*70)

        val_src = images_dir / 'val'
        val_dst = output_dir / 'val'

        success, errors = process_folder(
            val_src, val_dst,
            scale_factor=scale_factor,
            num_workers=num_workers
        )
        total_success += success
        total_errors += errors

    print(f"\n✅ Scale {scale_factor}x complete: {total_success} images")
    if total_errors > 0:
        print(f"❌ Errors: {total_errors}")

    return total_success, total_errors


def main():
    parser = argparse.ArgumentParser(description='Multi-Scale Balloon Dataset Downsampling')
    parser.add_argument('--scale', type=int, default=None,
                        help='Single scale factor (e.g., 2, 8, 16)')
    parser.add_argument('--scales', type=int, nargs='+', default=None,
                        help='Multiple scale factors (e.g., --scales 2 8 16)')
    parser.add_argument('--output-dir', type=str, default=None,
                        help='Custom output directory (default: base_dir)')
    parser.add_argument('--workers', type=int, default=None,
                        help='Number of parallel workers')
    parser.add_argument('--train-only', action='store_true',
                        help='Process only train split')
    parser.add_argument('--val-only', action='store_true',
                        help='Process only val split')
    args = parser.parse_args()

    # Base paths (relative to script location)
    base_dir = Path(__file__).parent.parent.resolve()
    output_base_dir = Path(args.output_dir) if args.output_dir else None

    # Determine which scales to process
    if args.scales:
        scale_factors = args.scales
    elif args.scale:
        scale_factors = [args.scale]
    else:
        # Default: create all new scales needed for multiscale experiment
        scale_factors = [2, 8, 16]

    print("="*70)
    print("🔽 Multi-Scale Balloon Dataset Downsampling")
    print("="*70)
    print(f"📐 Scales to process: {scale_factors}")
    print(f"📁 Base directory: {base_dir}")

    # Process each scale
    overall_success = 0
    overall_errors = 0

    for scale in scale_factors:
        success, errors = process_scale(
            base_dir, scale, args.workers,
            args.train_only, args.val_only, output_base_dir
        )
        overall_success += success
        overall_errors += errors

    # Summary
    print("\n" + "="*70)
    print("🎉 ALL SCALES COMPLETED!")
    print("="*70)
    print(f"✅ Total images processed: {overall_success}")
    print(f"❌ Total errors: {overall_errors}")
    print(f"📁 Output directories:")
    output_location = output_base_dir if output_base_dir else base_dir
    for scale in scale_factors:
        print(f"   - {output_location / f'balloon_lr_{scale}x'}")


if __name__ == '__main__':
    main()
