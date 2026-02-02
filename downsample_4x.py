"""
COCO Dataset 4x Bicubic Downsampling Script
============================================
train2017 ve val2017 görüntülerini 4x küçültür (bicubic interpolation)
"""

import os
import argparse
from pathlib import Path
from PIL import Image
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
import multiprocessing


def downsample_image(args):
    """Tek bir görüntüyü 4x küçült"""
    src_path, dst_path, scale_factor = args
    
    try:
        # Hedef dosya zaten varsa atla
        dst_path_png = dst_path.with_suffix(".png")
        if dst_path_png.exists():
            return True, f"{src_path.name} (skipped)"
        
        # Görüntüyü yükle
        img = Image.open(src_path).convert("RGB")
        
        # Yeni boyut hesapla (4x küçültme)
        new_width = max(1, round(img.width / scale_factor))
        new_height = max(1, round(img.height / scale_factor))
        
        # Bicubic ile resize
        img_resized = img.resize(
            (new_width, new_height),
            resample=Image.Resampling.BICUBIC
        )
        
        # PNG olarak kaydet
        dst_path_png.parent.mkdir(parents=True, exist_ok=True)
        img_resized.save(dst_path_png, format="PNG", optimize=True)
        
        return True, src_path.name
    except Exception as e:
        return False, f"{src_path.name}: {str(e)}"


def process_folder(src_folder, dst_folder, scale_factor=4, num_workers=None):
    """Klasördeki tüm görüntüleri işle"""
    src_folder = Path(src_folder)
    dst_folder = Path(dst_folder)
    
    # Desteklenen uzantılar
    extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
    
    # Görüntü listesi
    image_files = [f for f in src_folder.iterdir() 
                   if f.suffix.lower() in extensions]
    
    print(f"📁 Kaynak: {src_folder}")
    print(f"📁 Hedef: {dst_folder}")
    print(f"🖼️  Toplam görüntü: {len(image_files)}")
    print(f"📐 Ölçek: 1/{scale_factor}x (bicubic)")
    
    # İşlenecek argümanları hazırla (stem kullan, uzantı yok)
    tasks = []
    for img_path in image_files:
        dst_path = dst_folder / img_path.stem  # uzantısız, .png downsample_image'da eklenir
        tasks.append((img_path, dst_path, scale_factor))
    
    # Paralel işleme
    if num_workers is None:
        num_workers = min(multiprocessing.cpu_count(), 16)
    
    print(f"⚙️  Worker sayısı: {num_workers}")
    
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
    
    print(f"\n✅ Başarılı: {success_count}")
    if error_count > 0:
        print(f"❌ Hatalı: {error_count}")
        for err in errors[:5]:
            print(f"   - {err}")
    
    return success_count, error_count


def main():
    parser = argparse.ArgumentParser(description='COCO 4x Bicubic Downsampling')
    parser.add_argument('--scale', type=int, default=4, help='Küçültme faktörü (default: 4)')
    parser.add_argument('--workers', type=int, default=None, help='Paralel worker sayısı')
    parser.add_argument('--train-only', action='store_true', help='Sadece train2017')
    parser.add_argument('--val-only', action='store_true', help='Sadece val2017')
    args = parser.parse_args()
    
    # Base paths (relative to script location)
    base_dir = Path(__file__).parent.parent.resolve()
    images_dir = base_dir / 'balloon'
    output_dir = base_dir / 'balloon_lr'  # Low Resolution output
    
    print("="*60)
    print("🔽 COCO 4x Bicubic Downsampling")
    print("="*60)
    
    total_success = 0
    total_errors = 0
    
    # Train2017
    if not args.val_only:
        print("\n" + "="*60)
        print("📦 Processing: train2017")
        print("="*60)
        
        # train2017 içinde train2017 klasörü var mı kontrol et
        train_src = images_dir / 'train'
        if not train_src.exists():
            train_src = images_dir / 'train'
        
        train_dst = output_dir / 'train'
        
        success, errors = process_folder(
            train_src, train_dst, 
            scale_factor=args.scale, 
            num_workers=args.workers
        )
        total_success += success
        total_errors += errors
    
    # Val2017
    if not args.train_only:
        print("\n" + "="*60)
        print("📦 Processing: val2017")
        print("="*60)
        
        # val2017 içinde val2017 klasörü var mı kontrol et
        val_src = images_dir / 'val'
        if not val_src.exists():
            val_src = images_dir / 'val'
        
        val_dst = output_dir / 'val'
        
        success, errors = process_folder(
            val_src, val_dst,
            scale_factor=args.scale,
            num_workers=args.workers
        )
        total_success += success
        total_errors += errors
    
    # Özet
    print("\n" + "="*60)
    print("🎉 TAMAMLANDI!")
    print("="*60)
    print(f"✅ Toplam başarılı: {total_success}")
    print(f"❌ Toplam hatalı: {total_errors}")
    print(f"📁 Çıktı dizini: {output_dir}")


if __name__ == '__main__':
    main()
