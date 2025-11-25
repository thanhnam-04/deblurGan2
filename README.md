# DeblurGAN2 - AI Image Deblurring

Ứng dụng khử mờ ảnh sử dụng Deep Learning với kiến trúc FPN Generator và GAN.

## 🌟 Tính năng

- ✨ Khử mờ ảnh tự động bằng AI
- 🖼️ Hỗ trợ nhiều định dạng ảnh (JPG, PNG, JPEG)
- 🌐 Giao diện web thân thiện với Streamlit
- 📊 Đánh giá chất lượng với PSNR và SSIM
- 🚀 Sử dụng GPU để tăng tốc xử lý

## 📋 Yêu cầu hệ thống

- Python >= 3.11
- CUDA (khuyến nghị, để sử dụng GPU)
- RAM >= 8GB

## 🔧 Cài đặt

### 1. Clone repository

```bash
git clone https://github.com/thanhnam-04/deblurGan2.git
cd deblurGan2
```

### 2. Tạo môi trường ảo

```bash
python -m venv venv
# Windows
.\venv\Scripts\Activate.ps1
# Linux/Mac
source venv/bin/activate
```

### 3. Cài đặt dependencies

**Sử dụng uv (khuyến nghị):**
```bash
uv pip install -e .
```

**Hoặc sử dụng pip:**
```bash
pip install -r requirements.txt
```

### 4. Tải model đã train

Đặt file model `.pth` vào thư mục gốc và cập nhật đường dẫn trong `main.py`:

```python
MODEL_PATH = "best_deblur_model_with_val_losses (2).pth"
```

## 🚀 Sử dụng

### Chạy ứng dụng web (Streamlit)

```bash
streamlit run app.py
```

Truy cập: http://localhost:8501

### Chạy deblur từ command line

```python
from main import deblur_image

# Deblur từ file local
deblur_image("input_blur.jpg", "output_sharp.jpg")

# Deblur từ URL
from main import deblur_from_url
deblur_from_url("https://example.com/image.jpg", "output.png")
```

## 📁 Cấu trúc thư mục

```
deblurGan2/
├── app.py              # Streamlit web app
├── main.py             # Model và xử lý ảnh
├── pyproject.toml      # Dependencies
├── requirements.txt    # Pip requirements
├── README.md           # Tài liệu
├── .gitignore          # Git ignore rules
└── *.pth               # Model weights (không push lên GitHub)
```

## 🏗️ Kiến trúc Model

- **Generator**: ImprovedFPNGenerator (Feature Pyramid Network)
- **Discriminator**: PatchGAN
- **Loss**: Adversarial Loss + Perceptual Loss + L1 Loss

## 📊 Kết quả

Model đạt được:
- **PSNR**: ~26.39 dB
- **SSIM**: ~0.7969

## 🛠️ Development

### Training model mới

```python
# Thêm code training của bạn ở đây
```

### Testing

```python
python main.py
```

## 📝 TODO

- [ ] Thêm support cho video deblurring
- [ ] Tối ưu hóa tốc độ inference
- [ ] Thêm nhiều kiến trúc model
- [ ] API REST endpoint

## 🤝 Đóng góp

Mọi đóng góp đều được chào đón! Hãy tạo Pull Request hoặc mở Issue.

## 📄 License

MIT License

## 👤 Tác giả

**Thanh Nam**
- GitHub: [@thanhnam-04](https://github.com/thanhnam-04)

## 🙏 Acknowledgments

- DeblurGAN paper
- PyTorch team
- Streamlit team

---

⭐ Nếu thấy hữu ích, hãy cho repo một star nhé!