"""
Sanity Check Before Phase 3 Training
=====================================
Verifies all prerequisites are ready before starting the 56-model training.

Checks:
1. Phase 1: SR upscaled images exist (48 datasets)
2. Phase 2: YOLO datasets prepared (56 total)
3. Training scripts: Scale-adaptive imgsz configured
4. YAML configs: All data files exist and valid
5. Test run: Quick 1-epoch training test

Usage:
    python sanity_check_before_training.py
    python sanity_check_before_training.py --quick-test  # Run 1-epoch test
"""

import argparse
from pathlib import Path
import yaml
import sys

BASE_DIR = Path(__file__).parent.parent.resolve()

# Colors for output
class Colors:
    GREEN = '\033[92m'
    YELLOW = '\033[93m'
    RED = '\033[91m'
    BLUE = '\033[94m'
    END = '\033[0m'

def print_section(title):
    print(f"\n{Colors.BLUE}{'='*70}")
    print(f"{title}")
    print(f"{'='*70}{Colors.END}")

def print_check(name, passed, details=""):
    status = f"{Colors.GREEN}✅ PASS{Colors.END}" if passed else f"{Colors.RED}❌ FAIL{Colors.END}"
    print(f"{status} - {name}")
    if details:
        print(f"       {details}")

def check_phase1_sr_images():
    """Check if Phase 1 SR upscaled images exist."""
    print_section("Phase 1: SR Upscaled Images (48 datasets)")

    sr_scales = ['16x_to_4x', '8x_to_2x', '4x_to_1x']
    param_combinations = [
        (0.0, 0.0), (0.0, 0.5), (0.0, 1.0), (0.0, 1.5),
        (0.5, 0.0), (0.5, 0.5), (0.5, 1.0), (0.5, 1.5),
        (1.0, 0.0), (1.0, 0.5), (1.0, 1.0), (1.0, 1.5),
        (1.5, 0.0), (1.5, 0.5), (1.5, 1.0), (1.5, 1.5),
    ]

    total = len(sr_scales) * len(param_combinations)
    found = 0

    for sr_key in sr_scales:
        for pix, sem in param_combinations:
            dataset_dir = BASE_DIR / f'balloon_sr_{sr_key}_pix{pix}_sem{sem}'
            train_dir = dataset_dir / 'train'
            val_dir = dataset_dir / 'val'

            if train_dir.exists() and val_dir.exists():
                train_imgs = list(train_dir.glob('*.png'))
                val_imgs = list(val_dir.glob('*.png'))
                if train_imgs and val_imgs:
                    found += 1

    print_check(f"SR upscaled datasets", found == total, f"{found}/{total} found")
    return found == total


def check_phase2_yolo_datasets():
    """Check if Phase 2 YOLO datasets are prepared."""
    print_section("Phase 2: YOLO Datasets (56 total)")

    checks = {}

    # 1. Baseline/downsampled YOLO (5)
    baseline_scales = [16, 8, 4, 2]
    baseline_found = 0
    for scale in baseline_scales:
        if scale == 4:
            yolo_dir = BASE_DIR / 'balloon_lr_yolo'
        else:
            yolo_dir = BASE_DIR / f'balloon_lr_{scale}x_yolo'

        if (yolo_dir / 'images' / 'train').exists() and (yolo_dir / 'labels' / 'train').exists():
            baseline_found += 1

    checks['baseline'] = (baseline_found, len(baseline_scales))

    # 2. Bicubic YOLO (3)
    bicubic_scales = ['16x_to_4x', '8x_to_2x', '4x_to_1x']
    bicubic_found = 0
    for scale_key in bicubic_scales:
        yolo_dir = BASE_DIR / f'balloon_bicubic_{scale_key}_yolo'
        if (yolo_dir / 'images' / 'train').exists() and (yolo_dir / 'labels' / 'train').exists():
            bicubic_found += 1

    checks['bicubic'] = (bicubic_found, len(bicubic_scales))

    # 3. SR YOLO (48)
    sr_scales = ['16x_to_4x', '8x_to_2x', '4x_to_1x']
    param_combinations = [
        (0.0, 0.0), (0.0, 0.5), (0.0, 1.0), (0.0, 1.5),
        (0.5, 0.0), (0.5, 0.5), (0.5, 1.0), (0.5, 1.5),
        (1.0, 0.0), (1.0, 0.5), (1.0, 1.0), (1.0, 1.5),
        (1.5, 0.0), (1.5, 0.5), (1.5, 1.0), (1.5, 1.5),
    ]

    sr_found = 0
    sr_total = len(sr_scales) * len(param_combinations)

    for sr_key in sr_scales:
        for pix, sem in param_combinations:
            yolo_dir = BASE_DIR / f'balloon_sr_{sr_key}_pix{pix}_sem{sem}_yolo'
            if (yolo_dir / 'images' / 'train').exists() and (yolo_dir / 'labels' / 'train').exists():
                sr_found += 1

    checks['sr'] = (sr_found, sr_total)

    # Print results
    print_check("Baseline YOLO datasets", checks['baseline'][0] == checks['baseline'][1],
                f"{checks['baseline'][0]}/{checks['baseline'][1]} found")
    print_check("Bicubic YOLO datasets", checks['bicubic'][0] == checks['bicubic'][1],
                f"{checks['bicubic'][0]}/{checks['bicubic'][1]} found")
    print_check("SR YOLO datasets", checks['sr'][0] == checks['sr'][1],
                f"{checks['sr'][0]}/{checks['sr'][1]} found")

    total_found = sum(c[0] for c in checks.values())
    total_expected = sum(c[1] for c in checks.values())

    return total_found == total_expected


def check_yaml_configs():
    """Check if all YAML config files exist and are valid."""
    print_section("YAML Configuration Files")

    yaml_files = []

    # Baseline YAMLs
    yaml_files.extend([
        'data_lr_16x.yaml',
        'data_lr_8x.yaml',
        'data_lr_4x.yaml',
        'data_lr_2x.yaml',
    ])

    # Bicubic YAMLs
    yaml_files.extend([
        'data_bicubic_16x_to_4x.yaml',
        'data_bicubic_8x_to_2x.yaml',
        'data_bicubic_4x_to_1x.yaml',
    ])

    # SR YAMLs (48)
    sr_scales = ['16x_to_4x', '8x_to_2x', '4x_to_1x']
    param_combinations = [
        (0.0, 0.0), (0.0, 0.5), (0.0, 1.0), (0.0, 1.5),
        (0.5, 0.0), (0.5, 0.5), (0.5, 1.0), (0.5, 1.5),
        (1.0, 0.0), (1.0, 0.5), (1.0, 1.0), (1.0, 1.5),
        (1.5, 0.0), (1.5, 0.5), (1.5, 1.0), (1.5, 1.5),
    ]

    for sr_key in sr_scales:
        for pix, sem in param_combinations:
            yaml_files.append(f'data_sr_{sr_key}_pix{pix}_sem{sem}.yaml')

    found = 0
    for yaml_file in yaml_files:
        yaml_path = BASE_DIR / yaml_file
        if yaml_path.exists():
            try:
                with open(yaml_path, 'r') as f:
                    data = yaml.safe_load(f)
                    # Check if required keys exist
                    if 'path' in data and 'train' in data and 'val' in data:
                        found += 1
            except:
                pass

    print_check("YAML config files", found == len(yaml_files), f"{found}/{len(yaml_files)} found and valid")
    return found == len(yaml_files)


def check_training_scripts():
    """Check if training scripts have scale-adaptive imgsz."""
    print_section("Training Scripts Configuration")

    scripts = {
        'train_sr_multiparam.py': 'SR models (48)',
        'train_bicubic_balloon.py': 'Bicubic models (3)',
        'train_yolo_multiscale.py': 'Baseline models (5)',
    }

    all_good = True
    for script_name, desc in scripts.items():
        script_path = BASE_DIR / 'scripts' / script_name
        if script_path.exists():
            content = script_path.read_text()
            has_scale_adaptive = 'SCALE_ADAPTIVE_IMGSZ' in content
            print_check(f"{script_name} ({desc})", has_scale_adaptive,
                       "Scale-adaptive imgsz configured" if has_scale_adaptive else "Missing scale-adaptive imgsz")
            all_good = all_good and has_scale_adaptive
        else:
            print_check(f"{script_name}", False, "Script not found")
            all_good = False

    return all_good


def run_quick_test():
    """Run a quick 1-epoch training test."""
    print_section("Quick Training Test (1 epoch)")

    import subprocess

    print("\nRunning 1-epoch test training on sr_16x_to_4x_pix1.0_sem1.0...")
    print("This will verify that training setup works correctly.\n")

    cmd = [
        'python', 'scripts/train_sr_multiparam.py',
        '--scale', '16x_to_4x',
        '--pix', '1.0',
        '--sem', '1.0',
        '--epochs', '1',
        '--batch', '4',  # Small batch for quick test
    ]

    try:
        result = subprocess.run(cmd, cwd=BASE_DIR, capture_output=True, text=True, timeout=300)
        success = result.returncode == 0 and 'Training Complete' in result.stdout
        print_check("1-epoch test training", success,
                   "Training completed successfully" if success else "Training failed - check logs")
        if not success and result.stderr:
            print(f"\n{Colors.RED}Error output:{Colors.END}")
            print(result.stderr[-500:])  # Last 500 chars
        return success
    except subprocess.TimeoutExpired:
        print_check("1-epoch test training", False, "Test timed out (>5 min)")
        return False
    except Exception as e:
        print_check("1-epoch test training", False, f"Error: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(description='Sanity check before Phase 3 training')
    parser.add_argument('--quick-test', action='store_true',
                       help='Run 1-epoch training test (takes ~2-5 minutes)')
    args = parser.parse_args()

    print(f"\n{Colors.BLUE}{'='*70}")
    print("Sanity Check Before Phase 3 Training (56 Models)")
    print(f"{'='*70}{Colors.END}")
    print(f"Base directory: {BASE_DIR}\n")

    results = {}

    # Run checks
    results['phase1'] = check_phase1_sr_images()
    results['phase2'] = check_phase2_yolo_datasets()
    results['yaml'] = check_yaml_configs()
    results['scripts'] = check_training_scripts()

    if args.quick_test:
        results['test'] = run_quick_test()

    # Summary
    print_section("Summary")

    total_checks = len(results)
    passed_checks = sum(results.values())

    if passed_checks == total_checks:
        print(f"\n{Colors.GREEN}{'='*70}")
        print(f"✅ ALL CHECKS PASSED ({passed_checks}/{total_checks})")
        print(f"{'='*70}{Colors.END}")
        print("\n🚀 Ready to start Phase 3 training!\n")
        print("Start training:")
        print("  python scripts/train_sr_multiparam.py --all-scales --all-params --epochs 100 --patience 20")
        return 0
    else:
        print(f"\n{Colors.RED}{'='*70}")
        print(f"❌ SOME CHECKS FAILED ({passed_checks}/{total_checks} passed)")
        print(f"{'='*70}{Colors.END}")
        print("\n⚠️  Fix the issues above before starting Phase 3.\n")

        if not results.get('phase2'):
            print("To run Phase 2 (prepare YOLO datasets):")
            print("  python scripts/prepare_sr_multiparam_yolo.py --all-scales --all-params")

        return 1


if __name__ == '__main__':
    sys.exit(main())
