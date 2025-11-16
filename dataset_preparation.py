"""
Video Frame Interpolation Dataset Hazırlama Scripti
Desteklenen dataset'ler:
1. Vimeo-90K (otomatik indirme + hazırlama)
2. Kendi videolarınız
3. UCF101
"""

import os
import cv2
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from pathlib import Path
from tqdm import tqdm
import numpy as np
from PIL import Image
import urllib.request
import zipfile
import shutil

# ============================================================================
# 1. VİMEO-90K DATASET LOADER
# ============================================================================

class Vimeo90KDataset(Dataset):
    """
    Vimeo-90K Triplet Dataset Loader
    
    Dataset yapısı:
    vimeo_triplet/
    ├── sequences/
    │   ├── 00001/
    │   │   ├── 0001/
    │   │   │   ├── im1.png
    │   │   │   ├── im2.png (hedef frame)
    │   │   │   └── im3.png
    │   │   └── ...
    │   └── ...
    ├── tri_trainlist.txt (opsiyonel)
    └── tri_testlist.txt (opsiyonel)
    """
    
    def __init__(self, root_dir, split='train', img_size=64, train_ratio=0.8):
        """
        Args:
            root_dir: Vimeo-90K dataset ana klasörü (vimeo_triplet/)
            split: 'train', 'val' veya 'test'
            img_size: Resize boyutu
            train_ratio: Train/test split oranı (list dosyası yoksa)
        """
        self.root_dir = Path(root_dir)
        self.img_size = img_size
        self.split = split
        
        # List dosyasını kontrol et
        list_file = self.root_dir / f'tri_{split}list.txt'
        
        if list_file.exists():
            # List dosyası varsa onu kullan
            print(f"📄 List dosyası bulundu: {list_file}")
            with open(list_file, 'r') as f:
                self.samples = [line.strip() for line in f.readlines()]
        else:
            # List dosyası yoksa otomatik oluştur
            print(f"⚠️  tri_{split}list.txt bulunamadı, otomatik oluşturuluyor...")
            self.samples = self._auto_discover_samples(train_ratio)
        
        self.transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
        ])
        
        print(f"✓ Vimeo-90K {split} set yüklendi: {len(self.samples)} örnek")
    
    def _auto_discover_samples(self, train_ratio):
        """Sequences klasöründen otomatik sample listesi oluştur."""
        sequences_dir = self.root_dir / 'sequences'
        
        if not sequences_dir.exists():
            raise FileNotFoundError(
                f"Sequences klasörü bulunamadı: {sequences_dir}\n"
                f"Dataset yapısı doğru mu?\n"
                f"Beklenen: {self.root_dir}/sequences/00001/0001/im*.png"
            )
        
        # Tüm sample'ları bul
        all_samples = []
        
        # 00001, 00002, ... klasörlerini tara
        for main_dir in sorted(sequences_dir.iterdir()):
            if not main_dir.is_dir():
                continue
            
            # 0001, 0002, ... alt klasörlerini tara
            for sub_dir in sorted(main_dir.iterdir()):
                if not sub_dir.is_dir():
                    continue
                
                # im1.png, im2.png, im3.png kontrolü
                im1 = sub_dir / 'im1.png'
                im2 = sub_dir / 'im2.png'
                im3 = sub_dir / 'im3.png'
                
                if im1.exists() and im2.exists() and im3.exists():
                    # Relative path: 00001/0001
                    relative_path = f"{main_dir.name}/{sub_dir.name}"
                    all_samples.append(relative_path)
        
        if not all_samples:
            raise RuntimeError(
                f"Hiç sample bulunamadı!\n"
                f"Kontrol edildi: {sequences_dir}\n"
                f"Beklenen yapı: sequences/00001/0001/im1.png"
            )
        
        print(f"  📊 Toplam {len(all_samples)} sample bulundu")
        
        # Train/val/test split
        np.random.seed(42)
        np.random.shuffle(all_samples)
        
        train_size = int(len(all_samples) * train_ratio)
        val_size = int(len(all_samples) * 0.1)
        
        if self.split == 'train':
            samples = all_samples[:train_size]
        elif self.split == 'val':
            samples = all_samples[train_size:train_size + val_size]
        else:  # test
            samples = all_samples[train_size + val_size:]
        
        print(f"  📦 {self.split} için {len(samples)} sample ayrıldı")
        
        return samples
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        # Örnek: 00001/0001
        sample_path = self.root_dir / 'sequences' / self.samples[idx]
        
        # 3 frame'i yükle
        im1_path = sample_path / 'im1.png'
        im2_path = sample_path / 'im2.png'  # Hedef (ortadaki frame)
        im3_path = sample_path / 'im3.png'
        
        im1 = Image.open(im1_path).convert('RGB')
        im2 = Image.open(im2_path).convert('RGB')
        im3 = Image.open(im3_path).convert('RGB')
        
        # Transform
        im1 = self.transform(im1)
        im2 = self.transform(im2)
        im3 = self.transform(im3)
        
        return {
            'frame_t': im1,      # İlk frame
            'frame_t1': im3,     # Son frame
            'target': im2        # Ortadaki frame (hedef)
        }


# ============================================================================
# 2. VİMEO-90K İNDİRME VE HAZIRLIK
# ============================================================================

def download_vimeo90k(save_dir='./data', download_test_only=True):
    """
    Vimeo-90K dataset'ini indirir ve hazırlar.
    
    Args:
        save_dir: Kayıt dizini
        download_test_only: True ise sadece test set (1.7GB)
                           False ise train+test (33GB)
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    # URL'ler
    if download_test_only:
        url = "http://data.csail.mit.edu/tofu/testset/vimeo_triplet_test.zip"
        zip_name = "vimeo_triplet_test.zip"
        print("📥 Test set indiriliyor (1.7 GB)...")
    else:
        url = "http://data.csail.mit.edu/tofu/dataset/vimeo_triplet.zip"
        zip_name = "vimeo_triplet.zip"
        print("📥 Train + Test set indiriliyor (33 GB)...")
        print("⚠️  Bu büyük bir dosya, zaman alabilir!")
    
    zip_path = save_dir / zip_name
    extract_dir = save_dir / 'vimeo_triplet'
    
    # Zaten indirilmiş mi kontrol et
    if extract_dir.exists():
        print(f"✓ Dataset zaten mevcut: {extract_dir}")
        return extract_dir
    
    # İndir
    print(f"İndirme başlıyor: {url}")
    
    def progress_hook(count, block_size, total_size):
        percent = int(count * block_size * 100 / total_size)
        print(f"\rİndirme: {percent}%", end='')
    
    try:
        urllib.request.urlretrieve(url, zip_path, progress_hook)
        print("\n✓ İndirme tamamlandı!")
    except Exception as e:
        print(f"\n✗ İndirme hatası: {e}")
        print("\nMANUEL İNDİRME:")
        print(f"1. Tarayıcıdan indirin: {url}")
        print(f"2. {zip_path} konumuna kaydedin")
        print(f"3. Tekrar çalıştırın")
        return None
    
    # Arşivi aç
    print("📦 Arşiv açılıyor...")
    try:
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(save_dir)
        print("✓ Arşiv açıldı!")
        
        # Zip dosyasını sil (isteğe bağlı)
        zip_path.unlink()
        print(f"✓ Dataset hazır: {extract_dir}")
        
    except Exception as e:
        print(f"✗ Arşiv açma hatası: {e}")
        return None
    
    return extract_dir


# ============================================================================
# 3. KENDİ VİDEOLARINIZDAN DATASET
# ============================================================================

class CustomVideoDataset(Dataset):
    """
    Kendi videolarınızdan dataset oluşturur.
    """
    
    def __init__(self, video_dir, img_size=64, frame_skip=1, max_frames_per_video=None):
        """
        Args:
            video_dir: Video dosyalarının bulunduğu klasör
            img_size: Resize boyutu
            frame_skip: Frame atlama (1=tüm frame'ler)
            max_frames_per_video: Her videodan max kaç frame alınacak
        """
        self.video_dir = Path(video_dir)
        self.img_size = img_size
        self.frame_skip = frame_skip
        self.max_frames_per_video = max_frames_per_video
        
        # Video dosyalarını bul
        video_extensions = ['.mp4', '.avi', '.mov', '.mkv']
        self.video_paths = []
        for ext in video_extensions:
            self.video_paths.extend(self.video_dir.glob(f'*{ext}'))
        
        if not self.video_paths:
            raise ValueError(f"Hiç video bulunamadı: {video_dir}")
        
        print(f"🎥 {len(self.video_paths)} video bulundu")
        
        # Tüm frame'leri çıkar
        self.samples = self._extract_all_frames()
        
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
        ])
    
    def _extract_all_frames(self):
        """Tüm videolardan frame'leri çıkarır."""
        all_samples = []
        
        for video_path in tqdm(self.video_paths, desc="Video'lar işleniyor"):
            frames = self._extract_video_frames(video_path)
            
            # Üçlü frame setleri oluştur
            for i in range(0, len(frames) - 2 * self.frame_skip, self.frame_skip):
                all_samples.append({
                    'frame_t': frames[i],
                    'target': frames[i + self.frame_skip],
                    'frame_t1': frames[i + 2 * self.frame_skip]
                })
                
                if self.max_frames_per_video and len(all_samples) >= self.max_frames_per_video:
                    break
        
        print(f"✓ Toplam {len(all_samples)} örnek oluşturuldu")
        return all_samples
    
    def _extract_video_frames(self, video_path):
        """Bir videodan frame'leri çıkarır."""
        cap = cv2.VideoCapture(str(video_path))
        frames = []
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # BGR -> RGB
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame)
            
            if self.max_frames_per_video and len(frames) >= self.max_frames_per_video * 3:
                break
        
        cap.release()
        return frames
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        
        return {
            'frame_t': self.transform(sample['frame_t']),
            'target': self.transform(sample['target']),
            'frame_t1': self.transform(sample['frame_t1'])
        }


# ============================================================================
# 4. UCF101 DATASET LOADER
# ============================================================================

class UCF101Dataset(Dataset):
    """
    UCF101 dataset'inden frame'leri kullanır.
    
    Dataset yapısı:
    UCF-101/
    ├── ApplyEyeMakeup/
    │   ├── v_ApplyEyeMakeup_g01_c01.avi
    │   └── ...
    └── ...
    """
    
    def __init__(self, root_dir, img_size=64, max_videos=None, frames_per_video=30):
        self.root_dir = Path(root_dir)
        self.img_size = img_size
        self.frames_per_video = frames_per_video
        
        # Tüm video dosyalarını bul
        video_paths = list(self.root_dir.rglob('*.avi'))
        
        if max_videos:
            video_paths = video_paths[:max_videos]
        
        print(f"🎥 {len(video_paths)} UCF101 video'su bulundu")
        
        # Frame'leri çıkar
        self.samples = []
        for video_path in tqdm(video_paths, desc="UCF101 işleniyor"):
            frames = self._extract_frames(video_path)
            
            # Üçlüler oluştur
            for i in range(len(frames) - 2):
                self.samples.append((frames[i], frames[i+1], frames[i+2]))
        
        print(f"✓ {len(self.samples)} örnek hazır")
        
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
        ])
    
    def _extract_frames(self, video_path):
        cap = cv2.VideoCapture(str(video_path))
        frames = []
        
        count = 0
        while count < self.frames_per_video:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame)
            count += 1
        
        cap.release()
        return frames
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        frame_t, frame_mid, frame_t1 = self.samples[idx]
        
        return {
            'frame_t': self.transform(frame_t),
            'target': self.transform(frame_mid),
            'frame_t1': self.transform(frame_t1)
        }


# ============================================================================
# 5. KULLANIM ÖRNEKLERİ VE YARDIMCI FONKSİYONLAR
# ============================================================================

def create_dataloaders(dataset_type='vimeo90k', data_dir='./data', 
                      img_size=64, batch_size=16, num_workers=4):
    """
    Dataset tipine göre train/val/test dataloader'ları oluşturur.
    
    Args:
        dataset_type: 'vimeo90k', 'custom', veya 'ucf101'
        data_dir: Veri dizini
        img_size: Frame boyutu
        batch_size: Batch size
        num_workers: DataLoader worker sayısı
    
    Returns:
        train_loader, val_loader, test_loader
    """
    
    if dataset_type == 'vimeo90k':
        # Vimeo-90K
        vimeo_dir = Path(data_dir) / 'vimeo_triplet'
        
        if not vimeo_dir.exists():
            vimeo_dir = Path(data_dir)
            if not (vimeo_dir / 'sequences').exists():
                raise RuntimeError(
                    f"Vimeo-90K dataset bulunamadı!\n"
                    f"Aranan: {vimeo_dir}/sequences/\n"
                    f"Lütfen dataset'in doğru konumda olduğundan emin olun."
                )
        
        print(f"📂 Dataset dizini: {vimeo_dir}")
        
        # Train, val ve test set'leri oluştur
        try:
            train_dataset = Vimeo90KDataset(vimeo_dir, 'train', img_size, train_ratio=0.7)
            val_dataset = Vimeo90KDataset(vimeo_dir, 'val', img_size, train_ratio=0.7)
            test_dataset = Vimeo90KDataset(vimeo_dir, 'test', img_size, train_ratio=0.7)
        except Exception as e:
            print(f"\n❌ Dataset yükleme hatası: {e}")
            print(f"\n🔍 Dataset yapısı kontrolü:")
            print(f"   Aranan: {vimeo_dir}/sequences/00001/0001/im1.png")
            raise
        
    elif dataset_type == 'custom':
        # Kendi videolarınız
        video_dir = Path(data_dir) / 'videos'
        if not video_dir.exists():
            raise FileNotFoundError(
                f"Video klasörü bulunamadı: {video_dir}\n"
                f"Videolarınızı {video_dir} klasörüne koyun!"
            )
        
        full_dataset = CustomVideoDataset(video_dir, img_size)
        
        # Train/val/test split (70/15/15)
        train_size = int(0.7 * len(full_dataset))
        val_size = int(0.15 * len(full_dataset))
        test_size = len(full_dataset) - train_size - val_size
        
        train_dataset, val_dataset, test_dataset = torch.utils.data.random_split(
            full_dataset, [train_size, val_size, test_size]
        )
        
    elif dataset_type == 'ucf101':
        # UCF101
        ucf_dir = Path(data_dir) / 'UCF-101'
        if not ucf_dir.exists():
            raise FileNotFoundError(
                f"UCF101 bulunamadı: {ucf_dir}\n"
                f"İndirin: https://www.crcv.ucf.edu/data/UCF101.php"
            )
        
        full_dataset = UCF101Dataset(ucf_dir, img_size, max_videos=100)
        
        # Split
        train_size = int(0.7 * len(full_dataset))
        val_size = int(0.15 * len(full_dataset))
        test_size = len(full_dataset) - train_size - val_size
        
        train_dataset, val_dataset, test_dataset = torch.utils.data.random_split(
            full_dataset, [train_size, val_size, test_size]
        )
    
    else:
        raise ValueError(f"Bilinmeyen dataset tipi: {dataset_type}")
    
    # DataLoader'ları oluştur
    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    print(f"\n✓ DataLoader'lar hazır:")
    print(f"  Train: {len(train_dataset)} örnek")
    print(f"  Val:   {len(val_dataset)} örnek")
    print(f"  Test:  {len(test_dataset)} örnek")
    
    return train_loader, val_loader, test_loader


# ============================================================================
# 6. ÖRNEK KULLANIM
# ============================================================================

if __name__ == "__main__":
    print("="*60)
    print("VIDEO FRAME INTERPOLATION - DATASET HAZIRLAMA")
    print("="*60)
    
    # SEÇENEK 1: Vimeo-90K (önerilen)
    print("\n[1] Vimeo-90K Dataset Kullanımı")
    print("-" * 60)
    
    try:
        train_loader, val_loader, test_loader = create_dataloaders(
            dataset_type='vimeo90k',
            data_dir='./data',
            img_size=64,
            batch_size=16
        )
        
        # Örnek batch kontrol et
        batch = next(iter(train_loader))
        print(f"\nÖrnek batch:")
        print(f"  frame_t shape: {batch['frame_t'].shape}")
        print(f"  target shape:  {batch['target'].shape}")
        print(f"  frame_t1 shape: {batch['frame_t1'].shape}")
        
    except Exception as e:
        print(f"⚠️  Hata: {e}")
    
    # SEÇENEK 2: Kendi videolarınız
    print("\n\n[2] Kendi Videolarınızı Kullanmak İçin:")
    print("-" * 60)
    print("1. ./data/videos/ klasörü oluşturun")
    print("2. MP4/AVI videolarınızı oraya koyun")
    print("3. Şu kodu çalıştırın:")
    print("""
    train_loader, val_loader, test_loader = create_dataloaders(
        dataset_type='custom',
        data_dir='./data',
        img_size=64,
        batch_size=16
    )
    """)
    
    print("\n" + "="*60)
    print("✓ Dataset hazırlama scripti hazır!")
    print("="*60)