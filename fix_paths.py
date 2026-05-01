"""
fix_paths.py — Cập nhật image_path trong CSV cho đúng với cấu trúc thư mục local.

Cấu trúc thư mục của bạn:
    Dataset/
        Train/
            Hu tieu/   (hoặc tên bất kỳ)
                301.png
        Validate/
            ...
        Test/
            ...

CSV cũ chứa đường dẫn từ máy khác:
    /Users/meomeo/Downloads/VN Food copy/Images/Train/Banh canh/1.jpg

Script này:
  1. Quét toàn bộ Dataset/ → build index {filename → local_path}
  2. Map từng image_path trong CSV sang local path
  3. Ghi đè CSV (hoặc lưu CSV mới nếu dùng --dry_run)

Chạy:
    python fix_paths.py                        # sửa thẳng vào CSV gốc
    python fix_paths.py --dry_run              # chỉ xem, không ghi
    python fix_paths.py --dataset_dir MyData   # nếu thư mục khác tên Dataset/
"""

import os
import argparse
import pandas as pd
from collections import defaultdict


# ─────────────────────────────────────────────────────────────────────────────
# Build index: filename → [path1, path2, ...]
# ─────────────────────────────────────────────────────────────────────────────

def build_index(dataset_dir: str) -> dict[str, list[str]]:
    """
    Quét đệ quy dataset_dir, trả về dict:
        { "filename.jpg": ["/abs/path/to/filename.jpg", ...] }
    Một tên file có thể xuất hiện ở nhiều split (Train/Val/Test).
    """
    index: dict[str, list[str]] = defaultdict(list)
    for root, dirs, files in os.walk(dataset_dir):
        # Bỏ qua thư mục ẩn
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        for fname in files:
            if fname.lower().endswith((".jpg", ".jpeg", ".png", ".webp", ".bmp")):
                full = os.path.abspath(os.path.join(root, fname))
                index[fname].append(full)
    return dict(index)


def build_split_index(dataset_dir: str) -> dict[tuple, str]:
    """
    Index chi tiết hơn: (split_folder, filename) → path
    split_folder = 'Train' | 'Validate' | 'Test' (không phân biệt hoa thường)

    Dùng khi cùng tên file xuất hiện ở nhiều split.
    """
    index: dict[tuple, str] = {}
    abs_base = os.path.abspath(dataset_dir)

    for root, dirs, files in os.walk(abs_base):
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        # Xác định split từ relative path
        rel = os.path.relpath(root, abs_base)
        parts = rel.replace("\\", "/").split("/")
        split_key = parts[0].lower() if parts else ""   # 'train' | 'validate' | 'test'

        for fname in files:
            if fname.lower().endswith((".jpg", ".jpeg", ".png", ".webp", ".bmp")):
                full = os.path.abspath(os.path.join(root, fname))
                index[(split_key, fname)] = full

    return index


# ─────────────────────────────────────────────────────────────────────────────
# Map split keyword từ CSV path sang thư mục local
# ─────────────────────────────────────────────────────────────────────────────

# Ánh xạ từ keyword trong đường dẫn CSV → split key dùng trong index
SPLIT_ALIASES = {
    "train":    "train",
    "validate": "validate",
    "val":      "validate",
    "test":     "test",
}

def detect_split(csv_path: str) -> str:
    """Đọc split từ đường dẫn CSV cũ, ví dụ '.../Train/Banh canh/1.jpg' → 'train'."""
    parts = csv_path.replace("\\", "/").split("/")
    for p in reversed(parts[:-1]):          # bỏ qua tên file cuối cùng
        key = p.lower()
        if key in SPLIT_ALIASES:
            return SPLIT_ALIASES[key]
    return "train"                          # fallback


# ─────────────────────────────────────────────────────────────────────────────
# Resolve 1 path
# ─────────────────────────────────────────────────────────────────────────────

def resolve(old_path: str, split_idx: dict, flat_idx: dict) -> str | None:
    """
    Thứ tự ưu tiên:
      1. Nếu file tồn tại luôn (path chạy được trên máy này) → giữ nguyên
      2. (split, filename) → path từ split_index
      3. filename → path từ flat_index (lấy cái đầu tiên)
    """
    if os.path.isfile(old_path):
        return old_path

    fname  = os.path.basename(old_path)
    split  = detect_split(old_path)

    # Thử chính xác split + filename
    key = (split, fname)
    if key in split_idx:
        return split_idx[key]

    # Thử flat (bỏ qua split)
    if fname in flat_idx:
        return flat_idx[fname][0]

    return None     # không tìm thấy


# ─────────────────────────────────────────────────────────────────────────────
# Xử lý 1 CSV
# ─────────────────────────────────────────────────────────────────────────────

def fix_csv(csv_path: str, split_idx: dict, flat_idx: dict,
            dry_run: bool = False, out_path: str = None):

    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    n_total   = len(df)
    n_fixed   = 0
    n_missing = 0
    missing_files = []

    new_paths = []
    for old in df["image_path"]:
        resolved = resolve(str(old), split_idx, flat_idx)
        if resolved:
            new_paths.append(resolved)
            if resolved != str(old):
                n_fixed += 1
        else:
            new_paths.append(str(old))  # giữ path cũ
            n_missing += 1
            missing_files.append(os.path.basename(str(old)))

    df["image_path"] = new_paths

    print(f"\n[fix_paths] {os.path.basename(csv_path)}")
    print(f"  Tổng:      {n_total}")
    print(f"  Đã sửa:    {n_fixed}")
    print(f"  Không tìm: {n_missing}")
    if missing_files:
        shown = list(set(missing_files))[:10]
        print(f"  → {shown}{'...' if len(set(missing_files)) > 10 else ''}")

    if not dry_run:
        save_to = out_path or csv_path
        df.to_csv(save_to, index=False, encoding="utf-8-sig")
        print(f"  ✓ Đã lưu → {save_to}")
    else:
        print("  (dry_run — không ghi file)")

    return n_missing


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(description="Fix image_path trong CSV cho đúng đường dẫn local")
    p.add_argument("--dataset_dir", default="Dataset",
                   help="Thư mục gốc chứa Train/Validate/Test (mặc định: Dataset/)")
    p.add_argument("--train_csv",   default="Dataset/train.csv")
    p.add_argument("--val_csv",     default="Dataset/val.csv")
    p.add_argument("--test_csv",    default="Dataset/test.csv")
    p.add_argument("--dry_run",     action="store_true",
                   help="Chỉ xem kết quả, không ghi đè")
    p.add_argument("--out_suffix",  default="",
                   help="Thêm hậu tố vào tên file output, ví dụ '_fixed' → train_fixed.csv")
    args = p.parse_args()

    if not os.path.isdir(args.dataset_dir):
        print(f"[ERROR] Không tìm thấy thư mục: {args.dataset_dir}")
        print("  Hãy chạy từ thư mục gốc vqa_food/ hoặc chỉ định --dataset_dir")
        return

    print(f"[fix_paths] Quét thư mục: {os.path.abspath(args.dataset_dir)}")
    split_idx = build_split_index(args.dataset_dir)
    flat_idx  = build_index(args.dataset_dir)
    print(f"  Tìm thấy {len(split_idx)} ảnh (split-indexed), {len(flat_idx)} tên file duy nhất")

    total_missing = 0
    for csv_path in [args.train_csv, args.val_csv, args.test_csv]:
        if not os.path.isfile(csv_path):
            print(f"  Bỏ qua (không tìm thấy): {csv_path}")
            continue

        if args.out_suffix:
            base, ext = os.path.splitext(csv_path)
            out_path = f"{base}{args.out_suffix}{ext}"
        else:
            out_path = None   # ghi đè file gốc

        total_missing += fix_csv(csv_path, split_idx, flat_idx,
                                 dry_run=args.dry_run, out_path=out_path)

    print("\n" + "="*50)
    if total_missing == 0:
        print("✅ Tất cả ảnh đã được map thành công!")
    else:
        print(f"⚠️  Còn {total_missing} ảnh không tìm được.")
        print("   Kiểm tra lại cấu trúc thư mục Dataset/ và tên file.")

    if not args.dry_run and total_missing == 0:
        print("\nBước tiếp theo:")
        print("  python train_A.py --decoder lstm --img_base Dataset/ --epochs 50")


if __name__ == "__main__":
    main()
