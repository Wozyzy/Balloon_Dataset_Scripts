"""
PiSA-SR Balloon Dataset Upscaling Script (Multi-Parameter)
===========================================================
Upscale low-resolution balloon images by 4x using PiSA-SR with multiple
(lambda_pix, lambda_sem) combinations for comprehensive parameter analysis.

Input datasets:
- balloon_lr_16x_yolo (128px) -> balloon_sr_16x_to_4x_pix{pix}_sem{sem} (512px)
- balloon_lr_8x_yolo (256px) -> balloon_sr_8x_to_2x_pix{pix}_sem{sem} (1024px)
- balloon_lr_4x_yolo (512px) -> balloon_sr_4x_to_1x_pix{pix}_sem{sem} (2048px)

Usage:
    # Single combination
    python upscale_sr_balloon.py --scale 16x_to_4x --pix 1.0 --sem 1.0

    # All combinations for one scale (16 combinations)
    python upscale_sr_balloon.py --scale 16x_to_4x --all-params

    # One group for one scale (4 combinations)
    python upscale_sr_balloon.py --scale 16x_to_4x --group 1

    # All combinations for all scales (48 total)
    python upscale_sr_balloon.py --all-scales --all-params

    # One group for all scales (12 combinations)
    python upscale_sr_balloon.py --all-scales --group 1
"""

import os
import sys
import argparse
from pathlib import Path
from PIL import Image
from tqdm import tqdm
import torch
import torchvision.transforms.functional as F
from torchvision import transforms

# PiSA-SR path
sys.path.insert(0, '/home/nekodu-01/Interns-Comfy-Trials/ikuru/PiSA-SR')
from pisasr import PiSASR_eval
from src.my_utils.wavelet_color_fix import wavelet_color_fix


# Base paths
BASE_DIR = Path('/home/nekodu-01/Interns-Comfy-Trials/ikuru/balloon_dataset')

# Parameter groups for comprehensive sweep (16 combinations total)
PARAM_GROUPS = {
    1: [(0.0, 0.0), (0.0, 0.5), (0.0, 1.0), (0.0, 1.5)],  # pix=0.0
    2: [(0.5, 0.0), (0.5, 0.5), (0.5, 1.0), (0.5, 1.5)],  # pix=0.5
    3: [(1.0, 0.0), (1.0, 0.5), (1.0, 1.0), (1.0, 1.5)],  # pix=1.0
    4: [(1.5, 0.0), (1.5, 0.5), (1.5, 1.0), (1.5, 1.5)],  # pix=1.5
}

# Scale-adaptive process_size for optimal quality
# Larger images need larger process_size to preserve detail
# Optimized for RTX 5090 32GB - Maximum quality settings
PROCESS_SIZES = {
    '16x_to_4x': 512,   # 128px -> 512px (2x increase for better quality)
    '8x_to_2x': 1024,   # 256px -> 1024px (2x increase for better quality)
    '4x_to_1x': 2048,   # 512px -> 2048px (2x increase for maximum quality)
}

# SR configurations: source_scale -> (input_dir, output_base_dir, target_description)
SR_CONFIGS = {
    '16x_to_4x': {
        'input_dir': BASE_DIR / 'balloon_lr_16x_yolo',
        'output_base': BASE_DIR,  # Will append: balloon_sr_16x_to_4x_pix{pix}_sem{sem}
        'description': '16x downsampled -> 4x resolution (~128px -> ~512px)',
    },
    '8x_to_2x': {
        'input_dir': BASE_DIR / 'balloon_lr_8x_yolo',
        'output_base': BASE_DIR,
        'description': '8x downsampled -> 2x resolution (~256px -> ~1024px)',
    },
    '4x_to_1x': {
        'input_dir': BASE_DIR / 'balloon_lr_yolo',  # Note: balloon_lr_yolo is 4x
        'output_base': BASE_DIR,
        'description': '4x downsampled -> 1x resolution (~512px -> ~2048px)',
    },
}


class PiSASRArgs:
    """PiSA-SR argument class"""
    def __init__(self, upscale=4, process_size=512, lambda_pix=1.0, lambda_sem=1.0):
        self.pretrained_model_path = '/home/nekodu-01/Interns-Comfy-Trials/ikuru/PiSA-SR/preset/models/stable-diffusion-2-1-base'
        self.pretrained_path = '/home/nekodu-01/Interns-Comfy-Trials/ikuru/PiSA-SR/pisa/pisa_sr.pkl'
        self.seed = 42
        self.process_size = process_size
        self.upscale = upscale
        self.align_method = 'wavelet'
        self.lambda_pix = lambda_pix
        self.lambda_sem = lambda_sem
        self.vae_decoder_tiled_size = 224
        self.vae_encoder_tiled_size = 1024
        self.latent_tiled_size = 96
        self.latent_tiled_overlap = 32
        self.mixed_precision = 'fp16'
        self.default = False


def load_pisasr_model(lambda_pix, lambda_sem, scale_key, upscale=4):
    """Load PiSA-SR model with scale-adaptive process_size"""
    print(f"\n Loading PiSA-SR model (pix={lambda_pix}, sem={lambda_sem}, scale={scale_key})...")

    # Scale-adaptive process_size for optimal quality
    process_size = PROCESS_SIZES.get(scale_key, 512)  # Default to 512 if unknown
    print(f"   Using process_size={process_size} for {scale_key}")

    args = PiSASRArgs(upscale=upscale, process_size=process_size,
                      lambda_pix=lambda_pix, lambda_sem=lambda_sem)

    model = PiSASR_eval(args)
    model.set_eval()

    print(" Model loaded!")
    return model, args


def process_image(model, args, img_path, output_path):
    """Upscale a single image with PiSA-SR"""
    try:
        # Load image (follow symlinks)
        real_path = img_path.resolve()
        input_image = Image.open(real_path).convert('RGB')
        ori_width, ori_height = input_image.size
        rscale = args.upscale

        # Minimum process size check
        min_process_size = 64

        # Scale up if image is too small
        if ori_width < min_process_size or ori_height < min_process_size:
            scale_factor = min_process_size / min(ori_width, ori_height)
            input_image = input_image.resize(
                (int(ori_width * scale_factor), int(ori_height * scale_factor)),
                Image.BICUBIC
            )
            ori_width, ori_height = input_image.size

        # Upscale by 4x using BICUBIC before PiSA-SR
        target_width = ori_width * rscale
        target_height = ori_height * rscale
        input_image = input_image.resize((target_width, target_height), Image.BICUBIC)

        # Make dimensions divisible by 8 (PiSA-SR requirement)
        new_width = input_image.width - input_image.width % 8
        new_height = input_image.height - input_image.height % 8
        if new_width != input_image.width or new_height != input_image.height:
            input_image = input_image.resize((new_width, new_height), Image.BICUBIC)
            
        # PiSA-SR inference
        with torch.no_grad():
            c_t = F.to_tensor(input_image).unsqueeze(0).cuda() * 2 - 1
            _, output_image = model(args.default, c_t, prompt='')

        # Post-process
        output_image = output_image * 0.5 + 0.5
        output_image = torch.clip(output_image, 0, 1)
        output_pil = transforms.ToPILImage()(output_image[0].cpu())

        # Color correction
        output_pil = wavelet_color_fix(target=output_pil, source=input_image)

        # Save as PNG
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_pil.save(output_path, format='PNG', optimize=True)

        return True
    except Exception as e:
        print(f"\nError processing {img_path.name}: {e}")
        return False


def process_split(model, args, input_dir, output_dir, split, force=False):
    """Process a dataset split (train/val)"""
    # Input path: balloon_lr_*_yolo/images/{split}
    input_split = input_dir / 'images' / split
    output_split = output_dir / split

    if not input_split.exists():
        print(f"Warning: {input_split} not found, skipping...")
        return 0, 0

    # Get all image files (PNG or JPG)
    image_files = list(input_split.glob('*.png'))
    if not image_files:
        image_files = list(input_split.glob('*.jpg'))

    print(f"\n  {split}: {len(image_files)} images")
    print(f"    Input:  {input_split}")
    print(f"    Output: {output_split}")

    success = 0
    skipped = 0

    for img_path in tqdm(image_files, desc=f'    {split} PiSA-SR'):
        # Output path (same name, .png extension)
        output_path = output_split / img_path.with_suffix('.png').name

        # Skip if exists (unless force=True)
        if output_path.exists() and not force:
            skipped += 1
            continue

        if process_image(model, args, img_path, output_path):
            success += 1

    return success, skipped


def upscale_dataset(config_key, lambda_pix=1.0, lambda_sem=1.0, output_base=None, force=False):
    """Upscale a single SR configuration
    
    Args:
        config_key: Scale configuration key (16x_to_4x, 8x_to_2x, 4x_to_1x)
        lambda_pix: Pixel loss weight
        lambda_sem: Semantic loss weight
        output_base: Custom output directory (default: use config's output_base)
        force: Force regeneration of existing files
    """
    config = SR_CONFIGS[config_key]
    input_dir = config['input_dir']
    actual_output_base = output_base if output_base else config['output_base']
    description = config['description']

    # Generate output directory name with pix/sem parameters
    output_dir = actual_output_base / f'balloon_sr_{config_key}_pix{lambda_pix}_sem{lambda_sem}'

    print("="*70)
    print(f"PiSA-SR Upscaling: {config_key}")
    print("="*70)
    print(f"  Description: {description}")
    print(f"  Input:  {input_dir}")
    print(f"  Output: {output_dir}")
    print(f"  Lambda (pix, sem): ({lambda_pix}, {lambda_sem})")

    # Check if input exists
    if not input_dir.exists():
        print(f"\nError: Input directory not found: {input_dir}")
        return False

    # Load model with scale-adaptive process_size
    model, args = load_pisasr_model(lambda_pix, lambda_sem, config_key)

    total_success = 0
    total_skipped = 0

    # Process train and val splits
    for split in ['train', 'val']:
        success, skipped = process_split(model, args, input_dir, output_dir, split, force=force)
        total_success += success
        total_skipped += skipped

    print(f"\n{config_key} completed!")
    print(f"  Processed: {total_success}, Skipped: {total_skipped}")

    # GPU memory cleanup
    del model
    torch.cuda.empty_cache()

    return True


def main():
    parser = argparse.ArgumentParser(description='PiSA-SR Balloon Dataset Upscaling (Multi-Parameter)')

    # Scale selection
    parser.add_argument('--scale', type=str, default=None,
                        help='Single scale: 16x_to_4x, 8x_to_2x, or 4x_to_1x')
    parser.add_argument('--all-scales', action='store_true',
                        help='Process all three scales')

    # Parameter selection
    parser.add_argument('--pix', type=float, default=None,
                        help='lambda_pix value (default: 1.0)')
    parser.add_argument('--sem', type=float, default=None,
                        help='lambda_sem value (default: 1.0)')
    parser.add_argument('--all-params', action='store_true',
                        help='Process all 16 parameter combinations')
    parser.add_argument('--group', type=int, default=None, choices=[1, 2, 3, 4],
                        help='Process one parameter group (1-4, 4 combinations each)')

    # Output options
    parser.add_argument('--output-dir', type=str, default=None,
                        help='Custom output directory (default: same as input base)')
    parser.add_argument('--force', action='store_true',
                        help='Force regeneration of existing files')

    args = parser.parse_args()

    # Custom output directory
    output_base = Path(args.output_dir) if args.output_dir else None

    # Determine which scales to process
    if args.all_scales:
        scales = ['16x_to_4x', '8x_to_2x', '4x_to_1x']
    elif args.scale:
        if args.scale not in SR_CONFIGS:
            print(f"\nError: Invalid scale '{args.scale}'")
            print(f"Valid options: {list(SR_CONFIGS.keys())}")
            return
        scales = [args.scale]
    else:
        print("\nUsage:")
        print("  Single combination:")
        print("    python upscale_sr_balloon.py --scale 16x_to_4x --pix 1.0 --sem 1.0")
        print("\n  All combinations for one scale (16 combinations):")
        print("    python upscale_sr_balloon.py --scale 16x_to_4x --all-params")
        print("\n  One group for one scale (4 combinations):")
        print("    python upscale_sr_balloon.py --scale 16x_to_4x --group 1")
        print("\n  All combinations for all scales (48 total):")
        print("    python upscale_sr_balloon.py --all-scales --all-params")
        print("\n  One group for all scales (12 combinations):")
        print("    python upscale_sr_balloon.py --all-scales --group 1")
        print("\nAvailable scales:")
        for key, config in SR_CONFIGS.items():
            print(f"  {key}: {config['description']}")
        return

    # Determine which parameter combinations to process
    if args.all_params:
        # All 16 combinations
        param_combinations = []
        for group_params in PARAM_GROUPS.values():
            param_combinations.extend(group_params)
    elif args.group:
        # One group (4 combinations)
        param_combinations = PARAM_GROUPS[args.group]
    elif args.pix is not None and args.sem is not None:
        # Single combination
        param_combinations = [(args.pix, args.sem)]
    else:
        # Default: single combination with pix=1.0, sem=1.0
        param_combinations = [(1.0, 1.0)]

    print("="*70)
    print("PiSA-SR Balloon Dataset Upscaling (Multi-Parameter)")
    print("="*70)
    print(f"  Base directory: {BASE_DIR}")
    if output_base:
        print(f"  Output directory: {output_base}")
    print(f"  Scales: {scales}")
    print(f"  Parameter combinations: {len(param_combinations)}")
    if len(param_combinations) <= 4:
        for pix, sem in param_combinations:
            print(f"    - pix={pix}, sem={sem}")
    else:
        print(f"    - Processing {len(param_combinations)} combinations")
    print(f"  Total datasets: {len(scales) * len(param_combinations)}")
    print(f"  Force regenerate: {args.force}")
    print("="*70)

    # Process each scale × parameter combination
    success_count = 0
    total_count = 0
    for scale in scales:
        for lambda_pix, lambda_sem in param_combinations:
            total_count += 1
            print(f"\n[{total_count}/{len(scales) * len(param_combinations)}] Processing {scale} with pix={lambda_pix}, sem={lambda_sem}")
            if upscale_dataset(scale, lambda_pix, lambda_sem, output_base=output_base, force=args.force):
                success_count += 1
            print()  # Blank line between datasets

    print("="*70)
    print("COMPLETED!")
    print("="*70)
    print(f"Successfully processed: {success_count}/{total_count} datasets")


if __name__ == '__main__':
    main()
