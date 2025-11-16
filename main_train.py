"""
Video Frame Interpolation (VFI) - Ana Eğitim Scripti

Bu script, 'dataset_preparation.py' dosyasındaki veri yükleyicileri kullanarak
basit bir sinir ağını eğitir.

Kullanım:
python main_train.py --dataset vimeo90k --data_dir ./data --epochs 50 --batch_size 16
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm  # Güzel bir ilerleme çubuğu için
import argparse  # Komut satırı argümanları için
import os

# 1. Veri yükleyici fonksiyonu kendi dosyanızdan import et
try:
    from dataset_preparation import create_dataloaders
except ImportError:
    print("HATA: 'dataset_preparation.py' dosyası bulunamadı.")
    print("Lütfen 'main_train.py' ve 'dataset_preparation.py' dosyalarının aynı klasörde olduğundan emin olun.")
    exit(1)


# 2. Basit bir VFI Modeli Tanımlama
# Not: Bu, gerçek bir VFI modeli için çok basit bir örnektir.
# Amacı, eğitim döngüsünün nasıl çalıştığını göstermektir.
# Girdi olarak 2 frame (t ve t+1) alır ve ortadaki frame'i (t+0.5) tahmin etmeye çalışır.

class SimpleVFINet(nn.Module):
    def __init__(self):
        super(SimpleVFINet, self).__init__()
        
        # Giriş kanalı: 2 frame * 3 kanal (RGB) = 6
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels=6, out_channels=32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2)  # 64x64 -> 32x32
        )
        
        self.bottleneck = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True)
        )
        
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2), # 32x32 -> 64x64
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            # Çıkış kanalı: 1 frame * 3 kanal (RGB) = 3
            nn.Conv2d(32, 3, kernel_size=3, padding=1),
            nn.Sigmoid()  # Piksel değerlerini 0-1 aralığına sıkıştır
        )

    def forward(self, frame_t, frame_t1):
        # İki giriş frame'ini kanal boyutunda birleştir (dim=1)
        # Shape: [Batch, 3, H, W] + [Batch, 3, H, W] -> [Batch, 6, H, W]
        x = torch.cat([frame_t, frame_t1], dim=1)
        
        x = self.encoder(x)
        x = self.bottleneck(x)
        x = self.decoder(x)
        return x


# 3. Bir Epoch için Eğitim Fonksiyonu
def train_one_epoch(model, loader, optimizer, loss_fn, device):
    model.train()  # Modeli eğitim moduna al
    total_loss = 0.0
    
    # tqdm ile ilerleme çubuğu
    loop = tqdm(loader, desc="Eğitim")
    
    for batch in loop:
        # Veriyi cihaz (GPU/CPU) üzerine taşı
        frame_t = batch['frame_t'].to(device)
        frame_t1 = batch['frame_t1'].to(device)
        target = batch['target'].to(device)
        
        # 1. Forward pass (İleri besleme)
        prediction = model(frame_t, frame_t1)
        
        # 2. Loss (Kayıp) hesapla
        loss = loss_fn(prediction, target)
        
        # 3. Backward pass (Geri yayılım)
        optimizer.zero_grad()  # Gradyanları sıfırla
        loss.backward()        # Gradyanları hesapla
        optimizer.step()       # Ağırlıkları güncelle
        
        total_loss += loss.item()
        
        # İlerleme çubuğunu güncelle
        loop.set_postfix(loss=loss.item())
        
    return total_loss / len(loader)


# 4. Doğrulama (Validation) Fonksiyonu
def validate(model, loader, loss_fn, device):
    model.eval()  # Modeli değerlendirme moduna al
    total_loss = 0.0
    
    # Gradyan hesaplamayı kapat
    with torch.no_grad():
        for batch in tqdm(loader, desc="Doğrulama"):
            frame_t = batch['frame_t'].to(device)
            frame_t1 = batch['frame_t1'].to(device)
            target = batch['target'].to(device)
            
            prediction = model(frame_t, frame_t1)
            loss = loss_fn(prediction, target)
            total_loss += loss.item()
            
    return total_loss / len(loader)


# 5. Ana (Main) Fonksiyon
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Kullanılan Cihaz: {device}")
    # Komut satırı argümanlarını tanımla
    parser = argparse.ArgumentParser(description="Video Frame Interpolation Eğitim Scripti")
    
    # dataset_preparation.py ve model.py'nin beklediği argümanlar
    parser.add_argument('--dataset', type=str, default='vimeo90k', help="Kullanılacak dataset (vimeo90k, custom, ucf101)")
    parser.add_argument('--data_dir', type=str, default='./data', help="Dataset'in bulunduğu ana klasör")
    parser.add_argument('--img_size', type=int, default=64, help="Frame'lerin yeniden boyutlandırılacağı boyut")
    
    # Eğitim için temel argümanlar
    parser.add_argument('--epochs', type=int, default=50, help="Toplam epoch sayısı")
    parser.add_argument('--batch_size', type=int, default=16, help="Batch boyutu")
    parser.add_argument('--lr', type=float, default=1e-3, help="Öğrenme oranı (Learning Rate)")
    parser.add_argument('--num_workers', type=int, default=4, help="Veri yükleme için worker sayısı")

    args = parser.parse_args()

    # Cihazı ayarla (Mümkünse GPU kullan)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Kullanılan Cihaz: {device}")

    # Checkpoint klasörünü oluştur
    os.makedirs("./checkpoints", exist_ok=True)

    # 1. Veri Yükleyicileri Oluştur
    print(f"'{args.dataset}' dataset'i '{args.data_dir}' konumundan yükleniyor...")
    try:
        train_loader, val_loader, test_loader = create_dataloaders(
            dataset_type=args.dataset,
            data_dir=args.data_dir,
            img_size=args.img_size,
            batch_size=args.batch_size,
            num_workers=args.num_workers
        )
    except Exception as e:
        print(f"\nHATA: Veri yüklenirken sorun oluştu: {e}")
        print("Lütfen 'data_dir' yolunuzun (--data_dir) doğru olduğundan emin olun.")
        print(f"Beklenen yapı için 'python model.py' testini çalıştırın.")
        return

    # 2. Modeli, Kayıp Fonksiyonunu ve Optimizasyonu Ayarla
    model = SimpleVFINet().to(device)
    
    # Kayıp Fonksiyonu: MSE (Mean Squared Error) piksel-piksel karşılaştırma için iyidir.
    loss_fn = nn.MSELoss()
    
    # Optimizasyon Algoritması: Adam
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    print("\nEğitim başlıyor...")
    
    best_val_loss = float('inf') # En iyi modeli kaydetmek için

    # 3. Ana Eğitim Döngüsü
    for epoch in range(args.epochs):
        print(f"\n--- Epoch {epoch+1} / {args.epochs} ---")
        
        train_loss = train_one_epoch(model, train_loader, optimizer, loss_fn, device)
        val_loss = validate(model, val_loader, loss_fn, device)
        
        print(f"Epoch {epoch+1} Tamamlandı | Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f}")
        
        # En iyi doğrulama kaybına sahip modeli kaydet
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_path = f"./checkpoints/best_model_epoch_{epoch+1}.pth"
            torch.save(model.state_dict(), save_path)
            print(f"✨ Yeni en iyi model kaydedildi: {save_path} (Val Loss: {val_loss:.6f})")

    print("\n" + "="*50)
    print("Eğitim Tamamlandı!")
    print(f"En iyi model './checkpoints' klasörüne kaydedildi.")
    print("="*50)

# Script doğrudan çalıştırıldığında main() fonksiyonunu çağır
if __name__ == "__main__":
    main()