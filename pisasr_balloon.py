"""
PiSA-SR Balloon Dataset Processing Script
==========================================
LR görüntüleri 4x upscale eder (PiSA-SR ile)
16 farklı (lambda_pix, lambda_sem) kombinasyonu destekler
4 terminalde paralel çalıştırılabilir

Kullanım:
    python pisasr_balloon.py --pix 1.0 --sem 1.0
    python pisasr_balloon.py --pix 1.0 --sem 1.0 --split val  # Sadece val
    python pisasr_balloon.py --group 1  # Group 1: pix=0.0, sem=[0.0, 0.5, 1.0, 1.5]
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

# Paths (relative to script location)
BASE_DIR = Path(__file__).parent.parent.resolve()
PISA_SR_DIR = BASE_DIR.parent / 'PiSA-SR'

# PiSA-SR path ekle
sys.path.insert(0, str(PISA_SR_DIR))
from pisasr import PiSASR_eval
from src.my_utils.wavelet_color_fix import wavelet_color_fix


# Base paths (already defined above)
INPUT_DIR = BASE_DIR / 'balloon_lr'      # Downsampled görüntüler
OUTPUT_BASE = BASE_DIR / 'balloon_sr'    # SR çıktıları


# 16 parametre kombinasyonu - 4 gruba bölünmüş
PARAM_GROUPS = {
    1: [(0.0, 0.0), (0.0, 0.5), (0.0, 1.0), (0.0, 1.5)],  # pix=0.0
    2: [(0.5, 0.0), (0.5, 0.5), (0.5, 1.0), (0.5, 1.5)],  # pix=0.5
    3: [(1.0, 0.0), (1.0, 0.5), (1.0, 1.0), (1.0, 1.5)],  # pix=1.0
    4: [(1.5, 0.0), (1.5, 0.5), (1.5, 1.0), (1.5, 1.5)],  # pix=1.5
}


class PiSASRArgs:
    """PiSA-SR için argüman sınıfı"""
    def __init__(self, upscale=4, process_size=1024, lambda_pix=1.0, lambda_sem=1.0):
        self.pretrained_model_path = str(PISA_SR_DIR / 'preset' / 'models' / 'stable-diffusion-2-1-base')
        self.pretrained_path = str(PISA_SR_DIR / 'pisa' / 'pisa_sr.pkl')
        self.seed = 42
        self.process_size = process_size
        self.upscale = upscale
        self.align_method = 'wavelet'
        self.lambda_pix = lambda_pix
        self.lambda_sem = lambda_sem
        self.vae_decoder_tiled_size = 224
        self.vae_encoder_tiled_size = 1024
        self.latent_tiled_size = 128  # 128x128 latent = 1024x1024 image (no tiling)
        self.latent_tiled_overlap = 32
        self.mixed_precision = 'fp16'
        self.default = False


def load_pisasr_model(lambda_pix, lambda_sem, upscale=4):
    """PiSA-SR modelini yükle"""
    print(f"\n🔧 PiSA-SR modeli yükleniyor (pix={lambda_pix}, sem={lambda_sem})...")

    # Balloon görüntüleri: LR ~256-512px → SR ~1024-2048px (4x upscale)
    # Original balloon dataset average: ~1408x1082
    args = PiSASRArgs(upscale=upscale, process_size=1024,
                      lambda_pix=lambda_pix, lambda_sem=lambda_sem)

    model = PiSASR_eval(args)
    model.set_eval()

    print("✅ Model yüklendi!")
    return model, args


def process_image(model, args, img_path, output_path):
    """Tek bir görüntüyü PiSA-SR ile upscale et"""
    try:
        # Görüntüyü yükle
        input_image = Image.open(img_path).convert('RGB')
        ori_width, ori_height = input_image.size
        rscale = args.upscale

        # Dinamik process_size: Görüntü boyutuna göre hesapla
        # PiSA-SR için minimum boyut kontrolü (çok küçük görüntülerde sorun olmaması için)
        min_process_size = 64  # Minimum işlem boyutu

        # Eğer görüntü çok küçükse, önce büyüt
        if ori_width < min_process_size or ori_height < min_process_size:
            scale_factor = min_process_size / min(ori_width, ori_height)
            input_image = input_image.resize(
                (int(ori_width * scale_factor), int(ori_height * scale_factor)),
                Image.LANCZOS
            )
            ori_width, ori_height = input_image.size

        # Upscale için resize (4x büyütme)
        target_width = ori_width * rscale
        target_height = ori_height * rscale
        input_image = input_image.resize((target_width, target_height), Image.LANCZOS)

        # 8'e bölünebilir boyut yap (PiSA-SR gereksinimi)
        new_width = input_image.width - input_image.width % 8
        new_height = input_image.height - input_image.height % 8
        if new_width != input_image.width or new_height != input_image.height:
            input_image = input_image.resize((new_width, new_height), Image.LANCZOS)

        # PiSA-SR inference
        with torch.no_grad():
            c_t = F.to_tensor(input_image).unsqueeze(0).cuda() * 2 - 1
            _, output_image = model(args.default, c_t, prompt='')

        # Post-process
        output_image = output_image * 0.5 + 0.5
        output_image = torch.clip(output_image, 0, 1)
        output_pil = transforms.ToPILImage()(output_image[0].cpu())

        # Renk düzeltme
        output_pil = wavelet_color_fix(target=output_pil, source=input_image)

        # PNG olarak kaydet
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_pil.save(output_path, format='PNG', optimize=True)

        return True
    except Exception as e:
        print(f"\n⚠️ Hata ({img_path.name}): {e}")
        return False


def process_split(model, args, split, lambda_pix, lambda_sem):
    """Belirli bir split'i (train/val) işle"""
    # Input/Output paths
    input_split = INPUT_DIR / split
    output_split = OUTPUT_BASE / f'pix{lambda_pix}_sem{lambda_sem}' / split

    if not input_split.exists():
        print(f"⚠️ {input_split} bulunamadı, atlanıyor...")
        return 0, 0

    # Tüm PNG görüntüleri topla
    image_files = list(input_split.glob('*.png'))
    if not image_files:
        # Belki jpg?
        image_files = list(input_split.glob('*.jpg'))

    print(f"\n📁 {split}: {len(image_files)} görüntü")
    print(f"   Input:  {input_split}")
    print(f"   Output: {output_split}")

    success = 0
    skipped = 0

    for img_path in tqdm(image_files, desc=f'{split} PiSA-SR'):
        # Output path (aynı isim, .png uzantısı)
        output_path = output_split / img_path.with_suffix('.png').name

        # Skip if exists
        if output_path.exists():
            skipped += 1
            continue

        if process_image(model, args, img_path, output_path):
            success += 1

    return success, skipped


def run_single_config(lambda_pix, lambda_sem, splits=['train', 'val']):
    """Tek bir parametre kombinasyonunu çalıştır"""
    print("="*70)
    print(f"🚀 PiSA-SR Processing: pix={lambda_pix}, sem={lambda_sem}")
    print("="*70)

    # Model yükle
    model, args = load_pisasr_model(lambda_pix, lambda_sem)

    total_success = 0
    total_skipped = 0

    for split in splits:
        success, skipped = process_split(model, args, split, lambda_pix, lambda_sem)
        total_success += success
        total_skipped += skipped

    print(f"\n✅ pix={lambda_pix}, sem={lambda_sem} tamamlandı!")
    print(f"   İşlenen: {total_success}, Atlanan: {total_skipped}")

    # GPU bellek temizle
    del model
    torch.cuda.empty_cache()

    return total_success, total_skipped


def run_group(group_id, splits=['train', 'val']):
    """Bir grup (4 kombinasyon) çalıştır"""
    if group_id not in PARAM_GROUPS:
        print(f"❌ Geçersiz grup ID: {group_id}. Geçerli: 1, 2, 3, 4")
        return

    configs = PARAM_GROUPS[group_id]

    print("="*70)
    print(f"🎯 GRUP {group_id}: {len(configs)} kombinasyon")
    print("="*70)
    for pix, sem in configs:
        print(f"   - pix={pix}, sem={sem}")
    print()

    for pix, sem in configs:
        run_single_config(pix, sem, splits)

    print(f"\n🎉 Grup {group_id} tamamlandı!")


def main():
    parser = argparse.ArgumentParser(description='PiSA-SR Balloon Dataset Processing')

    # Tek kombinasyon için
    parser.add_argument('--pix', type=float, default=None, help='lambda_pix değeri')
    parser.add_argument('--sem', type=float, default=None, help='lambda_sem değeri')

    # Grup için
    parser.add_argument('--group', type=int, default=None,
                        help='Parametre grubu (1-4). Her grup 4 kombinasyon içerir.')

    # Split seçimi
    parser.add_argument('--split', type=str, default=None,
                        help='Sadece belirli split: train veya val')

    # Tüm kombinasyonlar
    parser.add_argument('--all', action='store_true', help='Tüm 16 kombinasyonu çalıştır')

    args = parser.parse_args()

    # Split belirleme
    if args.split:
        splits = [args.split]
    else:
        splits = ['train', 'val']

    print("="*70)
    print("🎈 PiSA-SR Balloon Dataset Processing")
    print("="*70)
    print(f"   Input:  {INPUT_DIR}")
    print(f"   Output: {OUTPUT_BASE}")
    print(f"   Splits: {splits}")
    print("="*70)

    # Çalıştırma modu
    if args.all:
        # Tüm 16 kombinasyon
        for group_id in [1, 2, 3, 4]:
            run_group(group_id, splits)
    elif args.group:
        # Belirli bir grup
        run_group(args.group, splits)
    elif args.pix is not None and args.sem is not None:
        # Tek kombinasyon
        run_single_config(args.pix, args.sem, splits)
    else:
        print("❌ Kullanım:")
        print("   python pisasr_balloon.py --pix 1.0 --sem 1.0     # Tek kombinasyon")
        print("   python pisasr_balloon.py --group 1               # Grup 1 (pix=0.0)")
        print("   python pisasr_balloon.py --group 2               # Grup 2 (pix=0.5)")
        print("   python pisasr_balloon.py --group 3               # Grup 3 (pix=1.0)")
        print("   python pisasr_balloon.py --group 4               # Grup 4 (pix=1.5)")
        print("   python pisasr_balloon.py --all                   # Tüm 16 kombinasyon")
        print("\n   Gruplar:")
        for g, configs in PARAM_GROUPS.items():
            print(f"   Grup {g}: {configs}")


if __name__ == '__main__':
    main()