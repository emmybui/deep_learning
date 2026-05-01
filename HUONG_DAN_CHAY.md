# Hướng Dẫn Chạy VQA Vietnamese Food — Từ Train Đến Demo

> **Dataset của bạn:** Train 3 960 mẫu · Val 2 376 mẫu · Test 1 683 mẫu · 440 ảnh train  
> **4 cấu hình bắt buộc:** A1 (LSTM) · A2 (Transformer) · B1 (zero-shot) · B2 (fine-tune)

---

## 0. Yêu cầu phần cứng

| Thành phần | Tối thiểu | Khuyến nghị |
|---|---|---|
| GPU | Apple Silicon (MPS) hoặc NVIDIA CUDA | NVIDIA CUDA (nhanh hơn) |
| RAM | 8 GB | 16 GB |
| Ổ cứng | 10 GB | 20 GB |

> - Trên **macOS (MPS)**: A1/A2 chạy được, nhưng thường chậm hơn CUDA.  
> - Không có GPU: vẫn chạy được nhưng rất chậm → giảm `--batch_size` và `--epochs` để test pipeline.

---

## 1. Cài đặt môi trường

### 1.1 Tạo môi trường ảo Python

```bash
# Tạo và kích hoạt virtualenv
python3 -m venv venv
source venv/bin/activate        # macOS / Linux
# venv\Scripts\activate         # Windows

# Nâng pip
pip install --upgrade pip
```

### 1.2 Cài thư viện

```bash
pip install -r requirements.txt
```

Nếu bị lỗi `bitsandbytes` trên máy không có GPU:

```bash
pip install -r requirements.txt --ignore-requires-python
pip install bitsandbytes --prefer-binary   # hoặc bỏ qua nếu không cần B2
```

### 1.3 Kiểm tra cài đặt

```bash
python3 -c "import torch; print('CUDA:', torch.cuda.is_available(), '| PyTorch:', torch.__version__)"
python3 -c "from transformers import BlipProcessor; print('transformers OK')"
```
```bash
python3 -c " 
import torch
print('PyTorch:', torch.__version__)
print('CUDA:', torch.cuda.is_available())
print('MPS :', torch.backends.mps.is_available())
if torch.backends.mps.is_available():
    print('→ Sẽ dùng MPS (Apple GPU)')
elif torch.cuda.is_available():
    print('→ Sẽ dùng CUDA')
else:
    print('→ Sẽ dùng CPU')
"
```
---

## 2. Cấu trúc thư mục bắt buộc

```
vqa_food/                      ← thư mục gốc (chạy tất cả lệnh từ đây)
├── config.py
├── demo.py
├── train_A.py
├── train_B.py
├── evaluate.py
├── compare.py
│
├── data/
│   ├── __init__.py
│   └── dataset.py
│
├── models/
│   ├── __init__.py
│   ├── image_encoder.py
│   ├── text_encoder.py
│   ├── fusion.py
│   ├── decoder.py
│   ├── model_A.py
│   └── model_B.py
│
└── Dataset/
    ├── train.csv
    ├── val.csv
    ├── test.csv
    ├── Train/
    │   ├── Banh canh/
    │   │   ├── 1.jpg
    │   │   └── ...
    │   └── ...
    ├── Validate/
    └── Test/
```

> ⚠️ **Lưu ý quan trọng:** File CSV của bạn chứa đường dẫn tuyệt đối từ máy cũ  
> (`/Users/meomeo/Downloads/VN Food copy/...`).  
> Tất cả lệnh train/test/demo đều cần thêm `--img_base Dataset/`  
> để script tự tìm lại ảnh theo tên file.

## 3. Train Hướng A — Kiến trúc rời

### 3.1 A1 — LSTM Decoder

```bash
python train_A.py \
    --decoder  lstm \
    --epochs   10 \
    --batch_size 32 \
    --img_base Dataset/
```

**Kết quả sau khi chạy:**
```
checkpoints/
└── A1_lstm/
    ├── best.pt          ← checkpoint tốt nhất (dùng để test/demo)
    ├── epoch_10.pt
    ├── epoch_20.pt
    └── history.json     ← loss/acc từng epoch
checkpoints/
├── q_vocab.json         ← vocabulary câu hỏi (tạo lần đầu tiên)
└── a_vocab.json         ← vocabulary câu trả lời
```

**Quan sát log:**
```
[A1_lstm] Epoch 001/050 | Train loss=4.2341 acc=0.1234 | Val loss=3.9812 acc=0.1456 | 45.2s
  ✓ Best model saved (val_loss=3.9812)
[A1_lstm] Epoch 002/050 | Train loss=3.5123 acc=0.2100 | Val loss=3.4512 acc=0.2300 | 43.8s
  ✓ Best model saved (val_loss=3.4512)
...
  Early stopping at epoch 28   ← dừng sớm nếu không cải thiện sau 8 epoch
```

> ⏱️ Thời gian ước tính: ~45 giây/epoch trên GPU 8GB → ~20 phút tổng (early stopping ~28 epoch)

**Theo dõi tiến độ (thanh %):**
- Script `train_A.py` trong project hiện tại đã có **progress bar theo batch** (Train/Val).  
- Nếu báo thiếu `tqdm`, cài thêm:

```bash
pip install tqdm
```

---

### 3.2 A2 — Transformer Decoder

Chạy **song song** hoặc **sau** A1 (dùng lại vocab đã tạo):

```bash
python train_A.py \
    --decoder  transformer \
    --epochs   10 \
    --batch_size 32 \
    --img_base Dataset/
```

**Kết quả:**
```
checkpoints/
└── A2_transformer/
    ├── best.pt
    └── history.json
```

> A2 thường hội tụ chậm hơn A1 (~5 epoch đầu loss cao hơn). Đây là bình thường.

---

## 4. Train Hướng B — Multimodal Pretrained

### 4.1 B1 — Zero-shot (không cần train)

Đánh giá luôn trên test set, không cần checkpoint:

```bash
python train_B.py \
    --mode      zero_shot \
    --translate \
    --img_base  Dataset/
```

**Kết quả lưu tại:**
```
logs/B1_zeroshot_results.json
```

> `--translate`: dịch câu hỏi tiếng Việt → tiếng Anh trước khi cho vào BLIP.  
> Lần đầu chạy sẽ tải model Helsinki-NLP (~300MB) và BLIP-VQA-base (~400MB).

---

### 4.2 B2 — Fine-tune BLIP + LoRA

```bash
python train_B.py \
    --mode       finetune \
    --epochs     10 \
    --batch_size 8 \
    --translate \
    --img_base   Dataset/
```

> Dùng `--batch_size 4` nếu VRAM < 8GB.

**Kết quả:**
```
checkpoints/
└── B2_blip_finetune/
    ├── best/                ← thư mục checkpoint Hugging Face format
    │   ├── config.json
    │   ├── pytorch_model.bin
    │   └── ...
    └── history.json
```

> ⏱️ Thời gian ước tính: ~3-5 phút/epoch trên GPU 8GB → ~30-50 phút tổng

---

## 5. Đánh giá & So sánh 4 cấu hình

```bash
python compare.py --img_base Dataset/ --batch_size 32
```

Script sẽ:
1. Load checkpoint A1, A2, đọc log B1, load B2
2. Chạy inference trên toàn bộ test set
3. Tính VQA Exact Match, BLEU, ROUGE-L, METEOR, BERTScore
4. In bảng so sánh ra terminal
5. Xuất file kết quả

**Kết quả xuất:**
```
logs/
├── A1_LSTM_eval.json
├── A2_Transformer_eval.json
├── comparison.json          ← bảng tổng hợp
└── comparison_chart.png     ← biểu đồ cột
```

**Ví dụ bảng kết quả:**
```
================================================================================
COMPARISON TABLE
================================================================================
Metric                 A1_LSTM             A2_Transformer      B2_FineTuned
--------------------------------------------------------------------------------
VQA_ExactMatch         0.3412              0.4156              0.5823
BLEU                   0.2891              0.3402              0.4712
ROUGE_L                0.4123              0.4789              0.6102
METEOR                 0.3512              0.4001              0.5341
BERTScore_F            0.7123              0.7512              0.8234
================================================================================
```

---

## 6. Demo Giao diện

### 6.1 Chạy demo với tất cả 4 model

```bash
python demo.py \
    --img_base  Dataset/ \
    --model_A1  checkpoints/A1_lstm/best.pt \
    --model_A2  checkpoints/A2_transformer/best.pt \
    --model_B1 \
    --model_B2  checkpoints/B2_blip_finetune/best \
    --port      7860
```

Mở trình duyệt: **http://localhost:7860**

### 6.2 Chỉ chạy model A (không cần BLIP)

```bash
python demo.py \
    --img_base Dataset/ \
    --model_A1 checkpoints/A1_lstm/best.pt \
    --model_A2 checkpoints/A2_transformer/best.pt
```

### 6.3 Chia sẻ link public (Gradio share)

```bash
python demo.py --model_A1 checkpoints/A1_lstm/best.pt --share
# → https://xxxxxxxx.gradio.live  (có hiệu lực 72 giờ)
```

---

## 7. Quy trình tổng thể (chạy lần lượt)

```bash
# ── Bước 0: Cài đặt ──────────────────────────────────────────────────────
pip install -r requirements.txt

# (Tuỳ chọn) Nếu CSV chứa đường dẫn cũ, có thể dùng 1 trong 2 cách:
# - Cách 1: Luôn truyền --img_base Dataset/ (khuyến nghị, đơn giản)
# - Cách 2: Chạy fix_paths.py để tạo *_fixed.csv rồi tự thay trong config.py

# ── Bước 1: Train A1 ─────────────────────────────────────────────────────
python train_A.py --decoder lstm        --img_base Dataset/ --epochs 50

# ── Bước 2: Train A2 ─────────────────────────────────────────────────────
python train_A.py --decoder transformer --img_base Dataset/ --epochs 50

# ── Bước 3: B1 zero-shot (không cần train) ───────────────────────────────
python train_B.py --mode zero_shot --translate --img_base Dataset/

# ── Bước 4: Train B2 ─────────────────────────────────────────────────────
python train_B.py --mode finetune --epochs 10 --batch_size 8 \
                  --translate --img_base Dataset/

# ── Bước 5: So sánh ──────────────────────────────────────────────────────
python compare.py --img_base Dataset/

# ── Bước 6: Demo ─────────────────────────────────────────────────────────
python demo.py \
    --img_base  Dataset/ \
    --model_A1  checkpoints/A1_lstm/best.pt \
    --model_A2  checkpoints/A2_transformer/best.pt \
    --model_B1 \
    --model_B2  checkpoints/B2_blip_finetune/best
```

---

## 8. Xử lý lỗi thường gặp

### ❌ `ModuleNotFoundError: No module named 'data'`
```bash
# Kiểm tra bạn đang đứng đúng thư mục gốc
pwd              # phải là .../vqa_food
ls data/         # phải có dataset.py và __init__.py
```

### ❌ `ModuleNotFoundError: No module named 'config'`
```bash
# Kiểm tra sys.path trong các file models/
# Mỗi file trong models/ cần có 2 dòng đầu:
# import os, sys
# sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
```

### ❌ `AttributeError: module 'config' has no attribute 'GRID_SIZE'`
```bash
# Trong project hiện tại, `config.py` đã có `GRID_SIZE = 7`.
# Nếu bạn lỡ xóa/merge thiếu thì thêm lại dòng này vào phần Image trong `config.py`:
# GRID_SIZE = 7
```

### ❌ Ảnh bị đen hết / `FileNotFoundError`
```bash
# Kiểm tra đường dẫn ảnh trong CSV
python3 -c "
import pandas as pd
df = pd.read_csv('Dataset/train.csv', encoding='utf-8-sig')
print(df['image_path'].iloc[0])
"
# Nếu ra /Users/meomeo/... thì LUÔN PHẢI thêm --img_base Dataset/
```

### ❌ CUDA out of memory
```bash
# Giảm batch size
python train_A.py --decoder lstm --batch_size 16 --img_base Dataset/
python train_B.py --mode finetune --batch_size 4 --img_base Dataset/
```

### ❌ `peft not installed` khi train B2
```bash
pip install peft>=0.10.0 accelerate>=0.28.0
```

### ❌ BERTScore chạy lâu / lỗi
```bash
# Tắt BERTScore khi debug nhanh (sửa trong evaluate.py)
metrics = compute_all_metrics(preds, refs, use_bertscore=False)
```

### ❌ `No module named 'underthesea'` (warning, không phải lỗi)
```bash
# underthesea là optional, fallback tách từ đơn giản vẫn hoạt động
# Cài để tách từ tiếng Việt chính xác hơn:
pip install underthesea
```

---

## 9. Tips tối ưu

**Muốn train nhanh hơn để test pipeline:**
```bash
# Chỉ train 5 epoch để xem pipeline chạy được không
python train_A.py --decoder lstm --epochs 5 --batch_size 16 --img_base Dataset/
```

**Resume train nếu bị ngắt giữa chừng:**
```bash
python train_A.py --decoder lstm \
    --resume checkpoints/A1_lstm/best.pt \
    --img_base Dataset/
```

**Theo dõi training real-time:**
- Khi chạy, progress bar sẽ hiển thị batch/ETA trực tiếp trong terminal.

**Kiểm tra nhanh model A1 trên 1 ảnh:**
```python
from PIL import Image
import sys; sys.path.insert(0, '.')
from demo import load_model_A, predict_A

model, q_vocab, a_vocab = load_model_A('checkpoints/A1_lstm/best.pt', 'lstm')
img = Image.open('Dataset/Test/Banh canh/1.jpg')
print(predict_A(model, q_vocab, a_vocab, img, 'Đây là món gì?'))
```
