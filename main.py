import os
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms, models
from tqdm import tqdm

from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

# ==================== MODEL ARCHITECTURE (SAME AS TRAINING) ====================

class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, 1, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(channels, channels, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
    
    def forward(self, x):
        residual = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += residual
        return self.relu(out)

class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=3, stride=1, padding=1, use_bn=True):
        super().__init__()
        layers = [nn.Conv2d(in_ch, out_ch, kernel_size, stride, padding, bias=not use_bn)]
        if use_bn:
            layers.append(nn.BatchNorm2d(out_ch))
        layers.append(nn.ReLU(inplace=True))
        self.block = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.block(x)

class ImprovedFPNGenerator(nn.Module):
    def __init__(self, in_channels=3, out_channels=3):
        super().__init__()
        
        backbone = models.resnet34(pretrained=False)  # Set to False for testing
        
        self.enc1 = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu)
        self.enc2 = nn.Sequential(backbone.maxpool, backbone.layer1)
        self.enc3 = backbone.layer2
        self.enc4 = backbone.layer3
        self.enc5 = backbone.layer4
        
        self.res5 = ResidualBlock(512)
        self.res4 = ResidualBlock(256)
        self.res3 = ResidualBlock(128)
        
        self.dec5 = nn.Sequential(ConvBlock(512, 256), ResidualBlock(256))
        self.dec4 = nn.Sequential(ConvBlock(256 + 256, 128), ResidualBlock(128))
        self.dec3 = nn.Sequential(ConvBlock(128 + 128, 64), ResidualBlock(64))
        self.dec2 = nn.Sequential(ConvBlock(64 + 64, 32), ResidualBlock(32))
        self.dec1 = ConvBlock(32 + 64, 32)
        
        self.up5 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.up4 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.up3 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.up2 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.up1 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        
        self.final = nn.Sequential(
            nn.Conv2d(32, 16, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, out_channels, 3, 1, 1),
            nn.Tanh()
        )
        
        self.input_conv = nn.Conv2d(in_channels, out_channels, 1)
    
    def forward(self, x):
        identity = x
        
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)
        e5 = self.enc5(e4)
        
        e5 = self.res5(e5)
        e4 = self.res4(e4)
        e3 = self.res3(e3)
        
        d5 = self.dec5(e5)
        d5 = self.up5(d5)
        
        d4 = torch.cat([d5, e4], dim=1)
        d4 = self.dec4(d4)
        d4 = self.up4(d4)
        
        d3 = torch.cat([d4, e3], dim=1)
        d3 = self.dec3(d3)
        d3 = self.up3(d3)
        
        d2 = torch.cat([d3, e2], dim=1)
        d2 = self.dec2(d2)
        d2 = self.up2(d2)
        
        d1 = torch.cat([d2, e1], dim=1)
        d1 = self.dec1(d1)
        d1 = self.up1(d1)
        
        out = self.final(d1)
        out = out + self.input_conv(identity)
        
        return out

# ==================== CONFIGURATION ====================

# CẤU HÌNH - CHỈNH SỬA PHẦN NÀY
MODEL_PATH = "best_deblur_model_with_val_losses (2).pth"  # Đường dẫn model đã train
TEST_BLUR_DIR = ""  # Thư mục ảnh blur test (bỏ trống nếu không dùng)
TEST_SHARP_DIR = ""  # Thư mục ảnh sharp (nếu có, bỏ trống nếu không dùng)
NUM_SAMPLES = 10  # Số ảnh hiển thị visualization (-1 = tất cả)

# ==================== SETUP ====================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🖥️  Device: {device}")

# Transform
transform_test = transforms.Compose([
    transforms.Resize((512, 512)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5]*3, std=[0.5]*3)
])

def denormalize(t):
    return (t * 0.5) + 0.5

# ==================== LOAD MODEL ====================

print("\n" + "="*70)
print("📦 LOADING MODEL")
print("="*70)

generator = ImprovedFPNGenerator().to(device)

try:
    checkpoint = torch.load(MODEL_PATH, map_location=device, weights_only=False)
    generator.load_state_dict(checkpoint['generator_state_dict'])
    print(f"✅ Model loaded successfully!")
    print(f"   Epoch: {checkpoint.get('epoch', 'N/A')}")
    print(f"   PSNR: {checkpoint.get('psnr', 'N/A'):.2f} dB")
    print(f"   SSIM: {checkpoint.get('ssim', 'N/A'):.4f}")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    raise

generator.eval()

# ==================== TEST ẢNH TỪ LINK ====================
import requests
from io import BytesIO

def deblur_from_url(url, save_path="output_deblur.png"):
    # Tải ảnh từ link
    response = requests.get(url)
    if response.status_code != 200:
        raise ValueError(f"❌ Không tải được ảnh từ URL: {url}")
    
    blur_img = Image.open(BytesIO(response.content)).convert("RGB")

    # Tiền xử lý
    blur_tensor = transform_test(blur_img).unsqueeze(0).to(device)

    # Suy luận
    with torch.no_grad():
        deblurred_tensor = generator(blur_tensor)

    # Giải chuẩn hóa và chuyển sang định dạng ảnh
    deblurred_np = denormalize(deblurred_tensor[0]).cpu().permute(1, 2, 0).numpy()
    deblurred_np = np.clip(deblurred_np, 0, 1)
    deblurred_img = Image.fromarray((deblurred_np * 255).astype(np.uint8))

    # Lưu ảnh
    deblurred_img.save(save_path)
    print(f"✅ Ảnh đã được khử mờ và lưu tại: {save_path}")

    # Hiển thị
    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.imshow(blur_img)
    plt.title("Ảnh mờ (Blur)")
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.imshow(deblurred_img)
    plt.title("Ảnh sau khử mờ (Deblurred)")
    plt.axis("off")

    plt.show()

# ==================== TEST ẢNH TỪ LOCAL HOẶC URL ====================
import cv2  # dùng để resize mượt hơn

def deblur_image(source, save_path="output_deblur.png"):
    """
    Hàm khử mờ ảnh bằng mô hình đã load sẵn.
    Có thể truyền vào:
        - URL (bắt đầu bằng 'http')
        - hoặc đường dẫn file local ('.jpg', '.png', ...)
    """

    # --- 1️⃣ Đọc ảnh ---
    if source.startswith("http"):
        print(f"🌐 Đang tải ảnh từ URL: {source}")
        response = requests.get(source)
        if response.status_code != 200:
            raise ValueError(f"❌ Không tải được ảnh từ URL: {source}")
        blur_img = Image.open(BytesIO(response.content)).convert("RGB")
    else:
        if not os.path.exists(source):
            raise FileNotFoundError(f"❌ Không tìm thấy ảnh tại: {source}")
        print(f"📁 Đang tải ảnh từ file local: {source}")
        blur_img = Image.open(source).convert("RGB")

    # 🔸 Lưu kích thước gốc
    original_size = blur_img.size  # (width, height)

    # --- 2️⃣ Tiền xử lý (Resize về 512x512 cho model) ---
    blur_tensor = transform_test(blur_img).unsqueeze(0).to(device)

    # --- 3️⃣ Suy luận ---
    with torch.no_grad():
        deblurred_tensor = generator(blur_tensor)

    # --- 4️⃣ Giải chuẩn hóa ---
    deblurred_np = denormalize(deblurred_tensor[0]).cpu().permute(1, 2, 0).numpy()
    deblurred_np = np.clip(deblurred_np, 0, 1)
    deblurred_img = (deblurred_np * 255).astype(np.uint8)

    # --- 🔸 Resize ảnh khử mờ về lại kích thước gốc ---
    w, h = original_size
    deblurred_resized = cv2.resize(deblurred_img, (w, h), interpolation=cv2.INTER_CUBIC)
    deblurred_img_pil = Image.fromarray(deblurred_resized)

    output_dir = "output_images"
    os.makedirs(output_dir, exist_ok=True)
    # Tạo đường dẫn đầy đủ cho file
    file_name = "deblurred.png"  
    save_path = os.path.join(output_dir, file_name)

    deblurred_img_pil.save(save_path)
    print(f"Ảnh đã được khử mờ và lưu tại: {save_path}")

    return save_path

    # # --- 6️⃣ Hiển thị ---
    # plt.figure(figsize=(10, 5))
    # plt.subplot(1, 2, 1)
    # plt.imshow(blur_img)
    # plt.title("Ảnh mờ (Blur)")
    # plt.axis("off")

    # plt.subplot(1, 2, 2)
    # plt.imshow(deblurred_img_pil)
    # plt.title("Ảnh sau khử mờ (Deblurred)")
    # plt.axis("off")

    # plt.show()

# ==================== EXAMPLE USAGE ====================
if __name__ == "__main__":
    # Ví dụ: khử mờ ảnh từ file local
    deblur_image("0.jpg")
    # Ví dụ: khử mờ ảnh từ URL
    # deblur_from_url("https://your-image-url.jpg")
    pass
