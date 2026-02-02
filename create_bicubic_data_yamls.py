"""
Create Bicubic Data YAML Configuration Files
=============================================
Generate YAML configuration files for Bicubic upscaled balloon datasets.

Usage:
    python create_bicubic_data_yamls.py
"""

from pathlib import Path


# Base directory
BASE_DIR = Path(__file__).parent.parent.resolve()

# Bicubic YAML configurations
BICUBIC_YAMLS = {
    '16x_to_4x': {
        'path': './balloon_bicubic_16x_to_4x_yolo',
        'resolution': '~512px (16x downsampled + 4x Bicubic)',
        'target_scale': '4x',
    },
    '8x_to_2x': {
        'path': './balloon_bicubic_8x_to_2x_yolo',
        'resolution': '~1024px (8x downsampled + 4x Bicubic)',
        'target_scale': '2x',
    },
    '4x_to_1x': {
        'path': './balloon_bicubic_4x_to_1x_yolo',
        'resolution': '~2048px (4x downsampled + 4x Bicubic)',
        'target_scale': '1x',
    },
}


YAML_TEMPLATE = """# Balloon Dataset Configuration for YOLOv8
# Bicubic Upscaled: {scale_name}
# Resolution: {resolution}
# Target Scale: {target_scale}

path: {path}
train: images/train
val: images/val

# Classes
names:
  0: balloon

# Number of classes
nc: 1
"""


def create_bicubic_yaml(scale_key):
    """Create a single Bicubic data YAML file."""
    config = BICUBIC_YAMLS[scale_key]
    output_file = BASE_DIR / f'data_bicubic_{scale_key}.yaml'

    content = YAML_TEMPLATE.format(
        scale_name=scale_key,
        resolution=config['resolution'],
        target_scale=config['target_scale'],
        path=config['path'],
    )

    output_file.write_text(content)
    print(f"  Created: {output_file.name}")

    return output_file


def main():
    print("="*70)
    print("Create Bicubic Data YAML Configuration Files")
    print("="*70)
    print(f"  Base directory: {BASE_DIR}")
    print()

    # Create all Bicubic YAML files
    created_files = []
    for scale_key in BICUBIC_YAMLS:
        yaml_file = create_bicubic_yaml(scale_key)
        created_files.append(yaml_file)

    print()
    print("="*70)
    print("COMPLETED!")
    print("="*70)
    print(f"Created {len(created_files)} YAML files:")
    for f in created_files:
        print(f"  - {f.name}")


if __name__ == '__main__':
    main()
