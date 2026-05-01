# 🍜 ViFood-VQA: Vietnamese Food Visual Question Answering

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-blue?style=for-the-badge&logo=python" />
  <img src="https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?style=for-the-badge&logo=pytorch" />
  <img src="https://img.shields.io/badge/HuggingFace-Transformers-FFD21E?style=for-the-badge&logo=huggingface" />
  <img src="https://img.shields.io/badge/License-MIT-green?style=for-the-badge" />
</p>

> **Final Project — Deep Learning Course**
> Hệ thống Hỏi đáp trên Ảnh (VQA) tiếng Việt chuyên biệt về **Món ăn Việt Nam**.
> Nhận đầu vào là ảnh món ăn + câu hỏi tiếng Việt → sinh câu trả lời tự nhiên.

---

## 📋 Mục lục

- [Giới thiệu](#-giới-thiệu)
- [Dataset](#-dataset)
- [Kiến trúc mô hình](#-kiến-trúc-mô-hình)
- [Cấu hình thực nghiệm](#-cấu-hình-thực-nghiệm)
- [Kết quả](#-kết-quả)
- [Cài đặt](#-cài-đặt)
- [Hướng dẫn sử dụng](#-hướng-dẫn-sử-dụng)
- [Demo](#-demo)
- [Cấu trúc thư mục](#-cấu-trúc-thư-mục)
- [Tài nguyên](#-tài-nguyên)

---

## 🎯 Giới thiệu

**ViFood-VQA** là hệ thống trả lời câu hỏi trực quan (VQA) bằng tiếng Việt, tập trung vào miền **món ăn Việt Nam**. Hệ thống kết hợp:

- **Học đa phương thức** (multimodal learning): thị giác + ngôn ngữ
- **Kiến trúc rời** (Hướng A): EfficientNet-B4 + PhoBERT + LSTM/Transformer decoder
- **Mô hình pretrained đa phương thức** (Hướng B): BLIP-2 zero-shot và fine-tuned

### Ví dụ
| Ảnh | Câu hỏi | Câu trả lời |
|-----|---------|-------------|
| 🍲 Ảnh bát phở | Món này có tên là gì? | Phở bò |
| 🥗 Ảnh gỏi cuốn | Món này có mấy cuốn? | Hai cuốn |
| 🍱 Ảnh cơm tấm | Màu sắc của món ăn là gì? | Vàng nâu |

---

## 📦 Dataset

### Thông tin tổng quan

| Tập | Số bộ (ảnh, câu hỏi, câu trả lời) | Số ảnh |
|-----|--------------------------------------|--------|
| Train | ≥ 2.000 | ≥ 200 |
| Validation | ~250 | ~25 |
| Test | ≥ 50 (thủ công) | ≥ 50 |

- **Nguồn ảnh**: Thu thập thủ công + crawl từ các trang ẩm thực Việt (Cooky, MonNgon, v.v.)
- **Câu hỏi**: Đa dạng theo 5 loại — Yes/No, đếm số lượng, nhận dạng tên món, thuộc tính (màu/mùi/thành phần), vị trí không gian
- **Câu trả lời**: ≤ 10 từ tiếng Việt
- **Tỉ lệ chia**: Train / Val / Test = 80 / 10 / 10

### Ví dụ định dạng dữ liệu (`data/annotations/train.json`)

```json
[
  {
    "image_id": "pho_bo_001",
    "image_path": "images/pho_bo_001.jpg",
    "question": "Đây là món gì?",
    "answer": "Phở bò",
    "question_type": "recognition"
  },
  {
    "image_id": "banh_mi_012",
    "image_path": "images/banh_mi_012.jpg",
    "question": "Bánh mì có nhân gì?",
    "answer": "Thịt nguội và rau",
    "question_type": "attribute"
  }
]
```

### Data Augmentation

```
Ảnh    : Random flip, rotation (±15°), color jitter, random crop
Văn bản: Paraphrase thủ công, back-translation (VI → EN → VI)
```

> 📥 Dataset đầy đủ: [HuggingFace Hub — ViFood-VQA Dataset](#) *(cập nhật sau)*

---

## 🧠 Kiến trúc mô hình

### Hướng A — Kiến trúc rời (Custom Architecture)

```
┌─────────────────────────────────────────────────────────────┐
│                        ViFood-VQA (Hướng A)                 │
│                                                             │
│  [Ảnh] ──► EfficientNet-B4 ──► Image Feature (1792-d)      │
│                                        │                    │
│                                      Fusion                 │
│                                   (Concat +                 │
│                                   Co-Attention)             │
│                                        │                    │
│  [Câu hỏi] ──► PhoBERT ──► Text Feature (768-d)            │
│                                        │                    │
│                             ┌──────────┴──────────┐        │
│                         LSTM Decoder        Transformer     │
│                           (Config A1)       Decoder         │
│                                            (Config A2)      │
│                                        │                    │
│                              [Câu trả lời tiếng Việt]       │
└─────────────────────────────────────────────────────────────┘
```

| Thành phần | Lựa chọn | Ghi chú |
|------------|---------|---------|
| Image Encoder | **EfficientNet-B4** | Pretrained ImageNet, đóng băng 70% lớp đầu |
| Text Encoder | **PhoBERT-base** | Pretrained tiếng Việt của VinAI |
| Fusion | Concat + Co-Attention | Cross-attention giữa 2 modality |
| Decoder A1 | **LSTM** (2 lớp, hidden 512) | Baseline decoder |
| Decoder A2 | **Transformer** (4 heads, 2 lớp) | So sánh với A1 |

### Hướng B — Multimodal Pretrained (BLIP-2)

```
[Ảnh] + [Câu hỏi VI] ──► (Dịch sang EN nếu cần)
         ──► BLIP-2 (ViT-G + Q-Former + LLM)
         ──► [Câu trả lời] ──► (Dịch lại VI nếu cần)
```

| Config | Mô tả | Chiến lược tiếng Việt |
|--------|-------|----------------------|
| **B1** | BLIP-2 zero-shot | Dịch câu hỏi VI → EN, output EN → VI |
| **B2** | BLIP-2 fine-tuned (LoRA) | Fine-tune trực tiếp trên dữ liệu VI |

---

## 🔬 Cấu hình thực nghiệm

| Config | Image Encoder | Text Encoder | Decoder | Ghi chú |
|--------|--------------|-------------|---------|---------|
| **A1** | EfficientNet-B4 | PhoBERT | LSTM | Baseline |
| **A2** | EfficientNet-B4 | PhoBERT | Transformer | So sánh decoder |
| **B1** | ViT-G (BLIP-2) | Q-Former | LLM | Zero-shot |
| **B2** | ViT-G (BLIP-2) | Q-Former | LLM | Fine-tuned LoRA |

---

## 📊 Kết quả

> *(Bảng kết quả sẽ được cập nhật sau khi hoàn tất thực nghiệm)*

| Config | VQA Accuracy | BLEU-4 | ROUGE-L | METEOR | BERTScore |
|--------|:------------:|:------:|:-------:|:------:|:---------:|
| A1 | - | - | - | - | - |
| A2 | - | - | - | - | - |
| B1 | - | - | - | - | - |
| B2 | - | - | - | - | - |

### Phân tích theo loại câu hỏi

| Loại câu hỏi | A1 | A2 | B2 |
|---|---|---|---|
| Yes / No | - | - | - |
| Đếm số lượng | - | - | - |
| Nhận dạng tên món | - | - | - |
| Thuộc tính | - | - | - |
| Không gian | - | - | - |

---

## ⚙️ Cài đặt

### Yêu cầu

- Python 3.10+
- CUDA 11.8+ (khuyến nghị GPU ≥ 16GB VRAM cho BLIP-2)
- RAM ≥ 16GB

### Clone repo & cài dependencies

```bash
git clone https://github.com/<your-username>/ViFood-VQA.git
cd ViFood-VQA

# Tạo môi trường ảo
python -m venv venv
source venv/bin/activate        # Linux/Mac
# hoặc: venv\Scripts\activate   # Windows

# Cài packages
pip install -r requirements.txt
```

### requirements.txt (chính)

```
torch>=2.0.0
torchvision>=0.15.0
transformers>=4.38.0
peft>=0.9.0
timm>=0.9.0
underthesea>=6.0.0
sacrebleu
rouge-score
bert-score
evaluate
Pillow
tqdm
matplotlib
gradio
```

---

## 🚀 Hướng dẫn sử dụng

### 1. Chuẩn bị dữ liệu

```bash
python scripts/prepare_data.py \
  --image_dir data/images/ \
  --annotation_dir data/annotations/ \
  --output_dir data/processed/
```

### 2. Huấn luyện Hướng A

```bash
# Config A1 — LSTM decoder
python train.py \
  --config configs/config_A1.yaml \
  --image_encoder efficientnet_b4 \
  --text_encoder phobert \
  --decoder lstm \
  --epochs 30 \
  --batch_size 32 \
  --lr 1e-4

# Config A2 — Transformer decoder
python train.py \
  --config configs/config_A2.yaml \
  --image_encoder efficientnet_b4 \
  --text_encoder phobert \
  --decoder transformer \
  --epochs 30 \
  --batch_size 32 \
  --lr 1e-4
```

### 3. Huấn luyện Hướng B (BLIP-2)

```bash
# B1 — Zero-shot (không cần train)
python evaluate.py --config configs/config_B1.yaml --zero_shot

# B2 — Fine-tune với LoRA
python train_blip2.py \
  --config configs/config_B2.yaml \
  --lora_r 16 \
  --lora_alpha 32 \
  --epochs 10 \
  --batch_size 8
```

### 4. Đánh giá

```bash
python evaluate.py \
  --config configs/config_A2.yaml \
  --checkpoint checkpoints/A2_best.pth \
  --test_data data/processed/test.json \
  --metrics vqa_accuracy bleu rouge bertscore
```

### 5. Inference đơn lẻ

```python
from src.inference import VQAInference

model = VQAInference(checkpoint="checkpoints/B2_best.pth", config="B2")
answer = model.predict(image_path="my_food.jpg", question="Đây là món gì?")
print(answer)  # → "Bún bò Huế"
```

---

## 🎨 Demo

### Chạy Gradio App

```bash
python app.py
# Mở trình duyệt tại: http://localhost:7860
```

### Screenshot

> *(Sẽ cập nhật sau khi hoàn tất giao diện)*

---

## 📁 Cấu trúc thư mục

```
ViFood-VQA/
│
├── data/
│   ├── images/                  # Ảnh gốc
│   ├── annotations/
│   │   ├── train.json
│   │   ├── val.json
│   │   └── test.json
│   └── processed/               # Dữ liệu đã tiền xử lý
│
├── src/
│   ├── models/
│   │   ├── image_encoder.py     # EfficientNet-B4 wrapper
│   │   ├── text_encoder.py      # PhoBERT wrapper
│   │   ├── fusion.py            # Co-attention fusion
│   │   ├── decoder_lstm.py      # LSTM decoder (A1)
│   │   ├── decoder_transformer.py  # Transformer decoder (A2)
│   │   └── blip2_vqa.py         # BLIP-2 wrapper (B1, B2)
│   ├── dataset.py               # Dataset & DataLoader
│   ├── metrics.py               # VQA Acc, BLEU, ROUGE, BERTScore
│   └── inference.py             # Inference pipeline
│
├── configs/
│   ├── config_A1.yaml
│   ├── config_A2.yaml
│   ├── config_B1.yaml
│   └── config_B2.yaml
│
├── scripts/
│   ├── prepare_data.py
│   └── augment_data.py
│
├── checkpoints/                 # Model weights (gitignored)
├── notebooks/                   # EDA & phân tích kết quả
├── app.py                       # Gradio demo
├── train.py                     # Training script (Hướng A)
├── train_blip2.py               # Training script (Hướng B)
├── evaluate.py                  # Evaluation script
├── requirements.txt
└── README.md
```

---

## 🗂️ Tài nguyên

| Loại | Link |
|------|------|
| 📄 Báo cáo | [Google Drive](#) *(cập nhật sau)* |
| 🎞️ Slide | [Google Drive](#) *(cập nhật sau)* |
| 🎬 Video Demo | [YouTube](#) *(cập nhật sau)* |
| 🤗 Dataset | [HuggingFace Hub](#) *(cập nhật sau)* |
| 💾 Checkpoints | [HuggingFace Hub](#) *(cập nhật sau)* |

---

## 👤 Tác giả

| Họ tên | MSSV | Vai trò |
|--------|------|---------|
| Bùi Thị Quỳnh Như | *(MSSV)* | *(Vai trò)* |

**Trường Đại học Tôn Đức Thắng** — Khoa Công nghệ Thông tin
Môn: Học Sâu (Deep Learning) — HK2 2024–2025

---

## 📜 License

Dự án này được phân phối dưới [MIT License](LICENSE).

---

<p align="center">Made with ❤️ and lots of Vietnamese food 🍜</p>
