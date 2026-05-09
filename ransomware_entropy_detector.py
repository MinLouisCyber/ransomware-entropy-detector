import sys
import argparse
import os
from pathlib import Path

# =============================================================================
# IMPORT CÁC MODULE TỪ LÕI (CORE)
# =============================================================================
from core.system_utils import check_admin_privileges, set_process_priority_low
from core.entropy import demo_entropy_calculation
from core.dataset import load_or_create_dataset
from core.model import train_model, load_model, save_model
from core.report import evaluate_and_report, visualize
from core.analyzer import realtime_detection_demo

# =============================================================================
# CẤU HÌNH ĐƯỜNG DẪN TÀI NGUYÊN
# =============================================================================
# Trỏ đường dẫn vào thư mục data/ để thư mục gốc luôn sạch sẽ
DATA_DIR = 'data'
DATASET_PATH = f'{DATA_DIR}/ransomware_dataset.csv'
MODEL_PATH   = f'{DATA_DIR}/ransomware_model.pkl'
REPORT_PATH  = f'{DATA_DIR}/ransomware_detection_results.png'
NEW_SAMPLES  = 50_000

def main():
    # Đảm bảo thư mục data/ tồn tại trước khi chạy
    os.makedirs(DATA_DIR, exist_ok=True)

    # ── 1. CLI arguments ───────────────────────────────────────────────────
    parser = argparse.ArgumentParser(
        description='Ransomware Entropy Detector v2.0 — Production-Grade (CLI Mode)'
    )
    parser.add_argument(
        '--scan-dir', type=str, default=None,
        help='Thư mục cần quét thời gian thực (mặc định: quét 3 file test)'
    )
    parser.add_argument(
        '--workers', type=int, default=4,
        help='Số worker song song khi quét (mặc định: 4)'
    )
    parser.add_argument(
        '--skip-train', action='store_true',
        help='Bỏ qua bước huấn luyện, chỉ load mô hình đã có'
    )
    args = parser.parse_args()

    print("=" * 62)
    print("  RANSOMWARE DETECTOR v2.0 — PRODUCTION-GRADE (CLI)")
    print("  ENTROPY SHANNON + RANDOM FOREST (19 FEATURES)")
    print("  Phòng Lab An toàn Thông tin – PTIT")
    print("=" * 62)

    # ── 2. Tiện ích hệ thống ───────────────────────────────────────────────
    if check_admin_privileges():
        print("  [SYS] ✅ Đang chạy với quyền Administrator/root")
    else:
        print("  [SYS] ⚠️  Không có quyền Admin — một số file hệ thống")
        print("             có thể không đọc được (System32, /proc…)")

    set_process_priority_low()

    # Bước 0: Demo tính entropy (có thể comment lại nếu không cần)
    demo_entropy_calculation()

    # ── 3. Chế độ chỉ Quét (Skip Train) ────────────────────────────────────
    if args.skip_train:
        print(f"\n[SKIP] Bỏ qua huấn luyện theo yêu cầu --skip-train")
        model = load_model(MODEL_PATH)
        if model is None:
            print("[ERROR] Chưa có mô hình. Chạy lại không có --skip-train để huấn luyện.")
            sys.exit(1)
            
        realtime_detection_demo(model, scan_dir=args.scan_dir, max_workers=args.workers)
        return

    # ── 4. Chế độ Huấn luyện đầy đủ ────────────────────────────────────────
    print(f"\n[BƯỚC 1] Chuẩn bị dataset (sinh thêm {NEW_SAMPLES:,} mẫu mới)...")
    df = load_or_create_dataset(new_samples=NEW_SAMPLES, dataset_path=DATASET_PATH)

    print(f"\n  Tổng mẫu   : {len(df):,}")
    print(f"  Tệp sạch   : {(df['label'] == 0).sum():,} mẫu")
    print(f"  Ransomware : {(df['label'] == 1).sum():,} mẫu")

    print(f"\n[BƯỚC 2] Huấn luyện mô hình...")
    # Thử nạp mô hình cũ (nếu có) để in log, sau đó vẫn train lại
    load_model(MODEL_PATH)   
    model, X_test, y_test, y_pred, y_prob = train_model(df)
    save_model(model, MODEL_PATH)

    print("\n[BƯỚC 3] Đánh giá mô hình...")
    cm, fi, auc = evaluate_and_report(model, X_test, y_test, y_pred, y_prob)

    print("\n[BƯỚC 4] Tạo biểu đồ trực quan hóa...")
    visualize(df, cm, fi, y_test, y_prob, save_path=REPORT_PATH)

    print("\n[BƯỚC 5] Realtime scan (phân tích file thực tế)...")
    realtime_detection_demo(model, scan_dir=args.scan_dir, max_workers=args.workers)

    print("\n" + "=" * 62)
    print(f"  HOÀN THÀNH — v2.0 Production-Grade")
    print(f"  Dataset   : {DATASET_PATH}  ({len(df):,} mẫu)")
    print(f"  Model     : {MODEL_PATH}")
    print(f"  Biểu đồ   : {REPORT_PATH}")
    print("=" * 62)

if __name__ == "__main__":
    main()