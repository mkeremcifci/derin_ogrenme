"""
Vimeo-90K Dataset Test Scripti
Dataset'in doğru yüklendiğini kontrol eder
"""

import sys
from pathlib import Path
import matplotlib.pyplot as plt

# Dataset modülünü import et
try:
    from dataset_preparation import Vimeo90KDataset, create_dataloaders
except ImportError:
    print("❌ dataset_preparation.py bulunamadı!")
    print("Lütfen bu scripti dataset_preparation.py ile aynı klasörde çalıştırın.")
    sys.exit(1)

def test_dataset_structure(data_dir='./data'):
    """Dataset yapısını kontrol et."""
    print("="*60)
    print("DATASET YAPI KONTROLÜ")
    print("="*60)
    
    data_path = Path(data_dir)
    
    # Ana klasör kontrolü
    print(f"\n📂 Ana dizin: {data_path.absolute()}")
    if not data_path.exists():
        print(f"❌ Klasör bulunamadı: {data_path}")
        return False
    print("✓ Ana dizin mevcut")
    
    # vimeo_triplet kontrolü
    vimeo_path = data_path / 'vimeo_triplet'
    if vimeo_path.exists():
        print(f"✓ vimeo_triplet klasörü bulundu: {vimeo_path}")
        sequences_path = vimeo_path / 'sequences'
    else:
        print(f"⚠️  vimeo_triplet klasörü yok, doğrudan sequences aranıyor...")
        sequences_path = data_path / 'sequences'
    
    # Sequences kontrolü
    print(f"\n📂 Sequences dizini: {sequences_path.absolute()}")
    if not sequences_path.exists():
        print(f"❌ Sequences klasörü bulunamadı: {sequences_path}")
        print("\n🔧 Beklenen yapı:")
        print("   data/")
        print("   └── vimeo_triplet/")
        print("       └── sequences/")
        print("           └── 00001/")
        print("               └── 0001/")
        print("                   ├── im1.png")
        print("                   ├── im2.png")
        print("                   └── im3.png")
        return False
    print("✓ Sequences klasörü mevcut")
    
    # İçerik kontrolü
    print(f"\n📊 İçerik analizi:")
    main_dirs = sorted([d for d in sequences_path.iterdir() if d.is_dir()])
    print(f"   Ana klasör sayısı: {len(main_dirs)}")
    
    if main_dirs:
        print(f"   İlk klasörler: {[d.name for d in main_dirs[:5]]}")
        
        # İlk klasörün içine bak
        first_dir = main_dirs[0]
        sub_dirs = sorted([d for d in first_dir.iterdir() if d.is_dir()])
        print(f"   {first_dir.name} içinde {len(sub_dirs)} alt klasör")
        
        if sub_dirs:
            # İlk sample'ı kontrol et
            first_sample = sub_dirs[0]
            im1 = first_sample / 'im1.png'
            im2 = first_sample / 'im2.png'
            im3 = first_sample / 'im3.png'
            
            print(f"\n📄 İlk sample kontrolü: {first_dir.name}/{first_sample.name}")
            print(f"   im1.png: {'✓' if im1.exists() else '❌'}")
            print(f"   im2.png: {'✓' if im2.exists() else '❌'}")
            print(f"   im3.png: {'✓' if im3.exists() else '❌'}")
            
            if all([im1.exists(), im2.exists(), im3.exists()]):
                print("\n✅ Dataset yapısı doğru!")
                return True
    
    print("\n❌ Dataset yapısı hatalı!")
    return False


def test_dataloader(data_dir='./data', img_size=64):
    """DataLoader'ı test et ve görselleştir."""
    print("\n" + "="*60)
    print("DATALOADER TESTİ")
    print("="*60)
    
    try:
        # DataLoader'ları oluştur
        train_loader, val_loader, test_loader = create_dataloaders(
            dataset_type='vimeo90k',
            data_dir=data_dir,
            img_size=img_size,
            batch_size=4,
            num_workers=0  # Test için 0
        )
        
        print("\n✅ DataLoader'lar başarıyla oluşturuldu!")
        
        # İlk batch'i al
        print("\n📦 İlk batch yükleniyor...")
        batch = next(iter(train_loader))
        
        print(f"\n📊 Batch bilgileri:")
        print(f"   frame_t shape:  {batch['frame_t'].shape}")
        print(f"   target shape:   {batch['target'].shape}")
        print(f"   frame_t1 shape: {batch['frame_t1'].shape}")
        print(f"   Değer aralığı:  [{batch['frame_t'].min():.3f}, {batch['frame_t'].max():.3f}]")
        
        # Görselleştir
        print("\n🎨 İlk örnek görselleştiriliyor...")
        visualize_sample(batch)
        
        return True
        
    except Exception as e:
        print(f"\n❌ DataLoader hatası: {e}")
        import traceback
        traceback.print_exc()
        return False


def visualize_sample(batch):
    """Bir batch'ten örnek görselleştir."""
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    
    # İlk örneği al
    frame_t = batch['frame_t'][0].permute(1, 2, 0).numpy()
    target = batch['target'][0].permute(1, 2, 0).numpy()
    frame_t1 = batch['frame_t1'][0].permute(1, 2, 0).numpy()
    
    axes[0].imshow(frame_t)
    axes[0].set_title('Frame t (Input 1)')
    axes[0].axis('off')
    
    axes[1].imshow(target)
    axes[1].set_title('Frame t+0.5 (Target)')
    axes[1].axis('off')
    
    axes[2].imshow(frame_t1)
    axes[2].set_title('Frame t+1 (Input 2)')
    axes[2].axis('off')
    
    plt.tight_layout()
    
    save_path = 'dataset_test_sample.png'
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"✓ Görsel kaydedildi: {save_path}")
    plt.show()


def count_total_samples(data_dir='./data'):
    """Toplam sample sayısını hesapla."""
    print("\n" + "="*60)
    print("SAMPLE SAYIM")
    print("="*60)
    
    data_path = Path(data_dir)
    vimeo_path = data_path / 'vimeo_triplet'
    
    if vimeo_path.exists():
        sequences_path = vimeo_path / 'sequences'
    else:
        sequences_path = data_path / 'sequences'
    
    if not sequences_path.exists():
        print(f"❌ Sequences klasörü bulunamadı: {sequences_path}")
        return
    
    total = 0
    main_dirs = [d for d in sequences_path.iterdir() if d.is_dir()]
    
    print(f"📊 {len(main_dirs)} ana klasör taranıyor...")
    
    for main_dir in main_dirs:
        for sub_dir in main_dir.iterdir():
            if not sub_dir.is_dir():
                continue
            
            im1 = sub_dir / 'im1.png'
            im2 = sub_dir / 'im2.png'
            im3 = sub_dir / 'im3.png'
            
            if all([im1.exists(), im2.exists(), im3.exists()]):
                total += 1
    
    print(f"\n✅ Toplam {total:,} geçerli sample bulundu")
    print(f"\n📊 Tahmini split:")
    print(f"   Train (70%): ~{int(total * 0.7):,} sample")
    print(f"   Val   (10%): ~{int(total * 0.1):,} sample")
    print(f"   Test  (20%): ~{int(total * 0.2):,} sample")


def main():
    """Ana test fonksiyonu."""
    print("\n" + "="*70)
    print(" " * 15 + "VİMEO-90K DATASET TEST")
    print("="*70)
    
    # Kullanıcıdan data dizinini al
    data_dir = input("\nDataset dizini (varsayılan: ./data): ").strip()
    if not data_dir:
        data_dir = './data'
    
    print(f"\n📂 Kullanılacak dizin: {Path(data_dir).absolute()}")
    
    # 1. Yapı kontrolü
    if not test_dataset_structure(data_dir):
        print("\n❌ Dataset yapısı hatalı, lütfen düzeltin!")
        return
    
    # 2. Sample sayımı
    count_total_samples(data_dir)
    
    # 3. DataLoader testi
    print("\n" + "-"*70)
    response = input("\nDataLoader testine devam edilsin mi? (y/n): ").strip().lower()
    
    if response == 'y':
        # Görüntü boyutunu sor
        img_size_input = input("\nGörüntü boyutu (varsayılan: 64): ").strip()
        img_size = int(img_size_input) if img_size_input else 64
        
        test_dataloader(data_dir, img_size)
    
    print("\n" + "="*70)
    print("✅ Test tamamlandı!")
    print("="*70)
    print("\nEğitim için hazırsınız! Şu komutu çalıştırabilirsiniz:")
    print(f"\npython main_train.py --dataset vimeo90k --data_dir {data_dir} --epochs 50")
    print("\n" + "="*70)


if __name__ == "__main__":
    main()