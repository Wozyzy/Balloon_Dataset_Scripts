"""
VIA JSON to YOLO Format Converter
==================================
Converts VIA (VGG Image Annotator) polygon annotations to YOLO bounding box format.

Input:  VIA JSON with polygon annotations
Output: YOLO .txt files with normalized bounding boxes

Usage:
    python convert_via_to_yolo.py
    python convert_via_to_yolo.py --split train
    python convert_via_to_yolo.py --split val
"""

import os
import json
import argparse
from pathlib import Path
from PIL import Image
from tqdm import tqdm


# Paths (relative to script location)
BASE_DIR = Path(__file__).parent.parent.resolve()
BALLOON_DIR = BASE_DIR / 'balloon'
OUTPUT_DIR = BASE_DIR / 'balloon_yolo'


def parse_via_json(via_json_path):
    """
    Parse VIA JSON annotation file.

    Args:
        via_json_path: Path to VIA JSON file

    Returns:
        Dictionary mapping filename to list of regions
    """
    with open(via_json_path, 'r') as f:
        via_data = json.load(f)

    annotations = {}

    for key, value in via_data.items():
        filename = value['filename']
        regions = value.get('regions', {})

        # Extract polygon coordinates from each region
        region_list = []
        for region_id, region in regions.items():
            shape_attrs = region.get('shape_attributes', {})
            if shape_attrs.get('name') == 'polygon':
                points_x = shape_attrs.get('all_points_x', [])
                points_y = shape_attrs.get('all_points_y', [])

                if points_x and points_y:
                    region_list.append({
                        'points_x': points_x,
                        'points_y': points_y
                    })

        if region_list:
            annotations[filename] = region_list

    return annotations


def polygon_to_bbox(points_x, points_y):
    """
    Convert polygon coordinates to bounding box.

    Args:
        points_x: List of x coordinates
        points_y: List of y coordinates

    Returns:
        Tuple (x_min, y_min, x_max, y_max)
    """
    x_min = min(points_x)
    x_max = max(points_x)
    y_min = min(points_y)
    y_max = max(points_y)

    return x_min, y_min, x_max, y_max


def normalize_bbox(bbox, img_width, img_height):
    """
    Convert bounding box to YOLO format (normalized center coordinates).

    Args:
        bbox: Tuple (x_min, y_min, x_max, y_max) in pixels
        img_width: Image width in pixels
        img_height: Image height in pixels

    Returns:
        Tuple (x_center, y_center, width, height) normalized to [0, 1]
    """
    x_min, y_min, x_max, y_max = bbox

    # Calculate center and dimensions
    x_center = (x_min + x_max) / 2.0
    y_center = (y_min + y_max) / 2.0
    width = x_max - x_min
    height = y_max - y_min

    # Normalize to [0, 1]
    x_center_norm = x_center / img_width
    y_center_norm = y_center / img_height
    width_norm = width / img_width
    height_norm = height / img_height

    return x_center_norm, y_center_norm, width_norm, height_norm


def convert_split(split):
    """
    Convert annotations for a specific split (train or val).

    Args:
        split: 'train' or 'val'
    """
    print(f"\n{'='*60}")
    print(f"Converting {split} split")
    print(f"{'='*60}")

    # Paths
    via_json_path = BALLOON_DIR / split / 'via_region_data.json'
    images_dir = BALLOON_DIR / split
    output_labels_dir = OUTPUT_DIR / 'labels' / split
    output_images_dir = OUTPUT_DIR / 'images' / split

    # Create output directories
    output_labels_dir.mkdir(parents=True, exist_ok=True)
    output_images_dir.mkdir(parents=True, exist_ok=True)

    # Parse VIA JSON
    print(f"\n📖 Parsing {via_json_path}...")
    annotations = parse_via_json(via_json_path)
    print(f"   Found {len(annotations)} annotated images")

    # Convert each annotated image
    success_count = 0
    skipped_count = 0
    total_regions = 0

    for filename, regions in tqdm(annotations.items(), desc=f'{split} conversion'):
        # Image path
        img_path = images_dir / filename

        if not img_path.exists():
            print(f"\n⚠️ Image not found: {filename}")
            skipped_count += 1
            continue

        # Get image dimensions
        try:
            with Image.open(img_path) as img:
                img_width, img_height = img.size
        except Exception as e:
            print(f"\n⚠️ Failed to open {filename}: {e}")
            skipped_count += 1
            continue

        # Convert polygons to YOLO format
        yolo_lines = []
        for region in regions:
            points_x = region['points_x']
            points_y = region['points_y']

            # Convert polygon to bounding box
            bbox = polygon_to_bbox(points_x, points_y)

            # Normalize to YOLO format
            x_center, y_center, width, height = normalize_bbox(
                bbox, img_width, img_height
            )

            # YOLO format: <class_id> <x_center> <y_center> <width> <height>
            # Class ID = 0 (balloon)
            yolo_line = f"0 {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}"
            yolo_lines.append(yolo_line)
            total_regions += 1

        # Write YOLO label file
        label_filename = Path(filename).stem + '.txt'
        label_path = output_labels_dir / label_filename

        with open(label_path, 'w') as f:
            f.write('\n'.join(yolo_lines) + '\n')

        # Create symlink to image (or copy if symlink fails)
        output_img_path = output_images_dir / filename
        if not output_img_path.exists():
            try:
                output_img_path.symlink_to(img_path.resolve())
            except OSError:
                # If symlink fails, copy the file
                import shutil
                shutil.copy2(img_path, output_img_path)

        success_count += 1

    print(f"\n✅ {split} split complete:")
    print(f"   Converted: {success_count} images")
    print(f"   Skipped:   {skipped_count} images")
    print(f"   Total regions: {total_regions}")
    print(f"   Average regions per image: {total_regions / success_count:.1f}")

    return success_count, skipped_count, total_regions


def verify_conversion(split):
    """
    Verify conversion by checking sample label files.

    Args:
        split: 'train' or 'val'
    """
    labels_dir = OUTPUT_DIR / 'labels' / split
    label_files = list(labels_dir.glob('*.txt'))

    if not label_files:
        print(f"\n⚠️ No label files found in {labels_dir}")
        return

    print(f"\n🔍 Verification ({split}):")
    print(f"   Total label files: {len(label_files)}")

    # Check first label file
    sample_label = label_files[0]
    print(f"   Sample: {sample_label.name}")

    with open(sample_label, 'r') as f:
        lines = f.readlines()

    print(f"   Lines: {len(lines)}")
    for i, line in enumerate(lines[:3]):  # Show first 3 lines
        print(f"      {i+1}: {line.strip()}")

    if len(lines) > 3:
        print(f"      ... ({len(lines) - 3} more)")


def main():
    parser = argparse.ArgumentParser(description='Convert VIA JSON to YOLO format')
    parser.add_argument('--split', type=str, default=None,
                        help='Convert specific split: train or val (default: both)')
    args = parser.parse_args()

    print("="*60)
    print("VIA JSON → YOLO Format Converter")
    print("="*60)
    print(f"Input:  {BALLOON_DIR}")
    print(f"Output: {OUTPUT_DIR}")
    print("="*60)

    # Determine which splits to process
    if args.split:
        splits = [args.split]
    else:
        splits = ['train', 'val']

    # Convert each split
    total_success = 0
    total_skipped = 0
    total_regions = 0

    for split in splits:
        success, skipped, regions = convert_split(split)
        total_success += success
        total_skipped += skipped
        total_regions += regions

    # Verify conversion
    print("\n" + "="*60)
    print("Verification")
    print("="*60)

    for split in splits:
        verify_conversion(split)

    # Summary
    print("\n" + "="*60)
    print("Summary")
    print("="*60)
    print(f"✅ Total converted: {total_success} images")
    print(f"⚠️ Total skipped:   {total_skipped} images")
    print(f"📦 Total regions:   {total_regions} balloon annotations")
    print(f"\n📂 Output structure:")
    print(f"   {OUTPUT_DIR}/")
    print(f"   ├── images/")
    print(f"   │   ├── train/ ({len(list((OUTPUT_DIR / 'images' / 'train').glob('*')))} images)")
    print(f"   │   └── val/   ({len(list((OUTPUT_DIR / 'images' / 'val').glob('*')))} images)")
    print(f"   └── labels/")
    print(f"       ├── train/ ({len(list((OUTPUT_DIR / 'labels' / 'train').glob('*.txt')))} labels)")
    print(f"       └── val/   ({len(list((OUTPUT_DIR / 'labels' / 'val').glob('*.txt')))} labels)")
    print("\n🎉 Conversion complete!")


if __name__ == '__main__':
    main()