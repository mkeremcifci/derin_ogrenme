"""
Video FPS Artırıcı (Frame Interpolation) Script'i

Bu script, 'main_train.py' ile eğitilmiş SimpleVFINet modelini kullanarak
bir videonun kare hızını (FPS) 2 katına çıkarır.

GEREKSİNİM:
pip install opencv-python-headless

KULLANIM:
python fps_booster.py --model_path ./checkpoints/best_model.pth \
                     --input_video ./giriş_videom.mp4 \
                     --output_video ./çıkış_videom_2x.mp4 \
                     --img_size 64
"""

import torch
import torch.nn as nn
import argparse
from PIL import Image
import torchvision.transforms as transforms
import os
import cv2  # OpenCV kütüphanesi
import numpy as np
from tqdm import tqdm

# ============================================================================
# 1. MODEL TANIMI
# 'main_train.py' ve 'predict.py' dosyasındaki model sınıfının BİREBİR AYNISI
# ============================================================================

class SimpleVFINet(nn.Module):
    def __init__(self):
        super(SimpleVFINet, self).__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels=6, out_channels=32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2)
        )
        self.bottleneck = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True)
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 3, kernel_size=3, padding=1),
            nn.Sigmoid()
        )

    def forward(self, frame_t, frame_t1):
        x = torch.cat([frame_t, frame_t1], dim=1)
        x = self.encoder(x)
        x = self.bottleneck(x)
        x = self.decoder(x)
        return x

# ============================================================================
# 2. YARDIMCI FONKSİYONLAR
# ============================================================================

def frame_to_tensor(frame_bgr, img_size, device):
    """OpenCV (Numpy BGR) kareyi, modelin beklediği Tensors'e çevirir."""
    # 1. BGR -> RGB
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    # 2. Numpy -> PIL Image
    image = Image.fromarray(frame_rgb)
    
    # 3. Eğitimdeki transformları uygula
    transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
    ])
    
    # 4. Tensöre çevir ve batch boyutu ekle [1, C, H, W]
    tensor = transform(image).unsqueeze(0)
    return tensor.to(device)

def tensor_to_frame(tensor):
    """Modelin çıktısı olan Tensör'ü, OpenCV (Numpy BGR) kareye çevirir."""
    # [1, C, H, W] -> [C, H, W]
    tensor = tensor.squeeze(0)
    
    # [C, H, W] -> [H, W, C] ve (0-1 aralığından 0-255 aralığına)
    frame_rgb = tensor.permute(1, 2, 0).cpu().numpy() * 255
    frame_rgb = frame_rgb.astype(np.uint8)
    
    # RGB -> BGR (OpenCV'nin video yazmak için beklediği format)
    frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
    return frame_bgr

def load_model(model_path, device):
    """Modeli yükler ve eval moduna alır."""
    print(f"📂 Model ağırlıkları yükleniyor: {model_path}")
    model = SimpleVFINet().to(device)
    try:
        model.load_state_dict(torch.load(model_path, map_location=device))
    except FileNotFoundError:
        print(f"❌ HATA: Model ağırlık dosyası bulunamadı: {model_path}")
        exit(1)
    
    model.eval()
    print("✓ Model yüklendi ve değerlendirme moduna alındı.")
    return model

# ============================================================================
# 3. ANA VİDEO İŞLEME FONKSİYONU
# ============================================================================

def process_video(args):
    """Videoyu işler, FPS'i 2'ye katlar."""
    
    device = torch.device(args.device)
    model = load_model(args.model_path, device)
    
    # 1. Giriş Videosunu Aç
    print(f"\n🎬 Giriş videosu açılıyor: {args.input_video}")
    cap = cv2.VideoCapture(args.input_video)
    if not cap.isOpened():
        print(f"❌ HATA: Video açılamadı: {args.input_video}")
        return

    # Video bilgilerini al
    original_fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    # DİKKAT: Çıkış çözünürlüğü, modelinizin eğitildiği boyut (img_size) olacaktır
    out_width = args.img_size
    out_height = args.img_size

    new_fps = original_fps * 2
    
    print(f"  > Orijinal: {original_fps:.2f} FPS, {frame_count} kare")
    print(f"  > Yeni Çıktı: {new_fps:.2f} FPS, ({out_width}x{out_height}) çözünürlük")

    # 2. Çıkış Videosu Yazıcısını Oluştur
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(args.output_video, fourcc, new_fps, (out_width, out_height))

    # 3. İlk Kareyi Oku
    ret, prev_frame_raw = cap.read()
    if not ret:
        print("❌ HATA: Video boş.")
        return

    # İlk kareyi yeniden boyutlandır ve TENSÖR'e çevir
    prev_tensor = frame_to_tensor(prev_frame_raw, args.img_size, device)
    
    # İlk kareyi (yeniden boyutlandırılmış halini) VİDEOYA YAZ
    prev_frame_resized = cv2.resize(prev_frame_raw, (args.img_size, args.img_size))
    writer.write(prev_frame_resized)
    
    print("\n🧠 Video işleniyor (FPS 2x artırılıyor)...")
    
    # İlerleme çubuğu
    pbar = tqdm(total=frame_count - 1, desc="Kareler işleniyor")

    while True:
        # 4. Sonraki Kareyi Oku
        ret, current_frame_raw = cap.read()
        if not ret:
            break  # Video bitti

        # Mevcut kareyi TENSÖR'e çevir
        current_tensor = frame_to_tensor(current_frame_raw, args.img_size, device)
        
        # 5. TAHMİN YAP
        with torch.no_grad():
            predicted_tensor = model(prev_tensor, current_tensor)
        
        # Tahmin edilen tensörü OpenCV karesine geri çevir
        predicted_frame_bgr = tensor_to_frame(predicted_tensor)

        # 6. ÇIKIŞA YAZ (Önce tahmin edilen, sonra orijinal)
        
        # 6a. TAHMİN EDİLEN ara kareyi yaz (örn: Frame 1.5)
        writer.write(predicted_frame_bgr)
        
        # 6b. Orijinal kareyi yaz (örn: Frame 2) - Çözünürlüğü eşleştir
        current_frame_resized = cv2.resize(current_frame_raw, (args.img_size, args.img_size))
        writer.write(current_frame_resized)

        # 7. Bir sonraki döngü için güncelle
        prev_tensor = current_tensor
        pbar.update(1)

    # 8. Kapat
    pbar.close()
    cap.release()
    writer.release()
    print(f"\n✅ Video başarıyla oluşturuldu: {args.output_video}")

# ============================================================================
# 4. BAŞLANGIÇ
# ============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Video FPS Artırıcı")
    
    parser.add_argument('--model_path', type=str, required=True, help="Eğitilmiş modelin (.pth) yolu")
    parser.add_argument('--input_video', type=str, required=True, help="İşlenecek giriş videosu (.mp4, .avi vb.)")
    parser.add_argument('--output_video', type=str, required=True, help="2x FPS'li çıkış videosunun kaydedileceği yol")
    parser.add_argument('--img_size', type=int, default=64, help="Modelin eğitildiği görüntü boyutu (Çıkış çözünürlüğü bu olacak)")
    parser.add_argument('--device', type=str, default="cuda" if torch.cuda.is_available() else "cpu", help="Kullanılacak cihaz (cuda/cpu)")

    args = parser.parse_args()
    
    if not os.path.exists(args.input_video):
        print(f"❌ HATA: Giriş videosu bulunamadı: {args.input_video}")
    else:
        process_video(args)