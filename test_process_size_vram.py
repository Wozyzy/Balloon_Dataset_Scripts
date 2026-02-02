#!/usr/bin/env python3
"""
Test VRAM usage with different process_size values for PiSA-SR
"""

import sys
import torch
from pathlib import Path
from PIL import Image

# PiSA-SR path
sys.path.insert(0, '/home/nekodu-01/Interns-Comfy-Trials/ikuru/PiSA-SR')
from pisasr import PiSASR_eval

BASE_DIR = Path('/home/nekodu-01/Interns-Comfy-Trials/ikuru/balloon_dataset')

class PiSASRArgs:
    """PiSA-SR argument class"""
    def __init__(self, process_size=1024):
        self.pretrained_model_path = '/home/nekodu-01/Interns-Comfy-Trials/ikuru/PiSA-SR/preset/models/stable-diffusion-2-1-base'
        self.pretrained_path = '/home/nekodu-01/Interns-Comfy-Trials/ikuru/PiSA-SR/pisa/pisa_sr.pkl'
        self.seed = 42
        self.process_size = process_size
        self.upscale = 4
        self.align_method = 'wavelet'
        self.lambda_pix = 1.0
        self.lambda_sem = 1.0
        self.vae_decoder_tiled_size = 224
        self.vae_encoder_tiled_size = 1024
        self.latent_tiled_size = 96
        self.latent_tiled_overlap = 32
        self.mixed_precision = 'fp16'
        self.default = False

def get_vram_usage():
    """Get current VRAM usage in GB"""
    if torch.cuda.is_available():
        return torch.cuda.memory_allocated() / 1024**3
    return 0

def test_process_size(process_size, test_image_path):
    """Test VRAM usage for a given process_size"""
    print(f"\n{'='*70}")
    print(f"Testing process_size = {process_size}")
    print(f"{'='*70}")

    # Clear VRAM
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    initial_vram = get_vram_usage()
    print(f"Initial VRAM: {initial_vram:.2f} GB")

    # Load model
    print(f"Loading PiSA-SR model...")
    args = PiSASRArgs(process_size=process_size)
    model = PiSASR_eval(args)
    model.set_eval()

    model_vram = get_vram_usage()
    print(f"After model load: {model_vram:.2f} GB (+{model_vram - initial_vram:.2f} GB)")

    # Process test image
    print(f"Processing test image...")
    img = Image.open(test_image_path).convert('RGB')
    print(f"  Image size: {img.size}")

    # Upscale
    output = model.inference(img)

    peak_vram = torch.cuda.max_memory_allocated() / 1024**3
    current_vram = get_vram_usage()

    print(f"After inference: {current_vram:.2f} GB")
    print(f"Peak VRAM: {peak_vram:.2f} GB")
    print(f"Total usage: {peak_vram:.2f} / 32.0 GB ({peak_vram/32*100:.1f}%)")

    # Cleanup
    del model, output
    torch.cuda.empty_cache()

    return peak_vram

if __name__ == '__main__':
    print("="*70)
    print("PiSA-SR VRAM Usage Test - RTX 5090 32GB")
    print("="*70)

    # Find a test image (use a large one)
    test_image = BASE_DIR / 'balloon_lr_yolo/images/train'
    test_images = list(test_image.glob('*.png'))

    if not test_images:
        print("Error: No test images found!")
        sys.exit(1)

    # Use first image as test
    test_img_path = test_images[0]
    print(f"\nTest image: {test_img_path.name}")

    # Test different process_sizes
    results = {}
    for ps in [512, 1024, 1536, 2048]:
        try:
            peak = test_process_size(ps, test_img_path)
            results[ps] = peak
        except RuntimeError as e:
            if 'out of memory' in str(e):
                print(f"\n❌ OUT OF MEMORY at process_size={ps}")
                results[ps] = None
                break
            else:
                raise

    # Summary
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)

    for ps, peak in results.items():
        if peak is not None:
            status = "✅ OK" if peak < 30 else "⚠️ High"
            print(f"process_size {ps:4d}: {peak:5.2f} GB / 32.0 GB  {status}")
        else:
            print(f"process_size {ps:4d}: ❌ OUT OF MEMORY")

    print("\n" + "="*70)
    print("RECOMMENDATION")
    print("="*70)

    # Find max safe process_size
    safe_sizes = {ps: peak for ps, peak in results.items() if peak and peak < 28}
    if safe_sizes:
        max_safe = max(safe_sizes.keys())
        print(f"\n✅ Maximum safe process_size: {max_safe}")
        print(f"   Peak VRAM: {safe_sizes[max_safe]:.2f} GB (leaves {32 - safe_sizes[max_safe]:.2f} GB headroom)")

        print(f"\nRecommended PROCESS_SIZES for maximum quality:")
        print(f"  '16x_to_4x': {min(512, max_safe)},")
        print(f"  '8x_to_2x':  {min(1024, max_safe)},")
        print(f"  '4x_to_1x':  {max_safe},")
    else:
        print("\n⚠️ Warning: Could not determine safe process_size")
