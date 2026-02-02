"""
Create Data YAML Configuration Files
=====================================
Generate data.yaml files for all low-resolution YOLO datasets.
"""

from pathlib import Path


def create_yaml(base_dir, scale_factor):
    """
    Create a data.yaml file for a specific scale.

    Args:
        base_dir: Base directory
        scale_factor: Scale factor (2, 4, 8, or 16)
    """
    # Resolution estimates
    resolutions = {
        2: '~1024x1010',
        4: '~512x505',
        8: '~256x252',
        16: '~128x126'
    }

    # YOLO dataset path
    if scale_factor == 4:
        dataset_path = './balloon_lr_yolo'
        yaml_name = 'data_lr_4x.yaml'
    else:
        dataset_path = f'./balloon_lr_{scale_factor}x_yolo'
        yaml_name = f'data_lr_{scale_factor}x.yaml'

    yaml_content = f"""# Balloon Dataset Configuration for YOLOv8
# Scale: 1/{scale_factor}x downsampled
# Resolution: {resolutions[scale_factor]} pixels

path: {dataset_path}
train: images/train
val: images/val

# Classes
names:
  0: balloon

# Number of classes
nc: 1
"""

    output_path = base_dir / yaml_name

    with open(output_path, 'w') as f:
        f.write(yaml_content)

    print(f"✅ Created: {output_path.name}")
    print(f"   Path: {dataset_path}")
    print(f"   Resolution: {resolutions[scale_factor]}")

    return output_path


def main():
    base_dir = Path(__file__).parent.parent.resolve()

    print("="*70)
    print("📝 Create Data YAML Configuration Files")
    print("="*70)
    print(f"📁 Base directory: {base_dir}\n")

    scales = [2, 4, 8, 16]
    created_files = []

    for scale in scales:
        yaml_path = create_yaml(base_dir, scale)
        created_files.append(yaml_path)
        print()

    print("="*70)
    print("🎉 COMPLETED!")
    print("="*70)
    print(f"✅ Created {len(created_files)} YAML files:")
    for path in created_files:
        print(f"   - {path.name}")


if __name__ == '__main__':
    main()
