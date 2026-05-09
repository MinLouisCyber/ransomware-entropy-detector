"""
core/dataset.py
===============
MODULE 2 — Tạo và quản lý tập dữ liệu giả lập

Hàm công khai:
  - generate_simulated_dataset(n_samples, random_state) → pd.DataFrame
  - load_or_create_dataset(new_samples, dataset_path)   → pd.DataFrame

Hằng số:
  - FEATURE_COLUMNS  : danh sách 19 tên đặc trưng dùng trong model
  - DATASET_PATH     : đường dẫn file CSV mặc định
  - NEW_SAMPLES      : số mẫu sinh thêm mỗi lần chạy
"""

import os
import random as _random

import numpy as np
import pandas as pd

# ── Hằng số ──────────────────────────────────────────────────────────────────
DATASET_PATH = 'ransomware_dataset.csv'
NEW_SAMPLES  = 50_000

# Danh sách đặc trưng theo thứ tự — phải khớp với thứ tự model nhận vào
FEATURE_COLUMNS = [
    # v1.0 — entropy cơ bản (6 features)
    'entropy_mean', 'entropy_std', 'entropy_max', 'entropy_min',
    'header_entropy', 'overall_entropy',
    # v1.0 — hành vi file (4 features)
    'file_size', 'has_crypto_api', 'write_read_ratio', 'extension_changed',
    # v2.0 — kháng-evasion (4 features)
    'high_entropy_ratio', 'null_block_ratio', 'bimodal_score', 'entropy_spread',
    # v2.0 FP-fix — xác nhận format nén (1 feature)
    'is_compressed_format',
    # v3.0 — thống kê nâng cao (4 features) — tổng: 19 features
    'chi_square_score', 'byte_autocorrelation',
    'monte_carlo_pi_err', 'header_body_contrast',
]


# ─────────────────────────────────────────────────────────────────────────────
# Sinh dataset giả lập
# ─────────────────────────────────────────────────────────────────────────────

def generate_simulated_dataset(n_samples: int = 2000,
                                random_state: int = 42) -> pd.DataFrame:
    """
    Tạo tập dữ liệu giả lập mô phỏng đặc trưng của tệp sạch và ransomware.

    Phân nhóm (4 nhóm):
      1. Tệp sạch thông thường (75% of safe)   → entropy thấp
      2. Tệp nén/media hợp pháp (25% of safe)  → entropy cao nhưng SAFE
      3. Ransomware toàn bộ (70% of ransom)     → AES full-encryption
      4. Ransomware ngắt quãng (30% of ransom)  → Intermittent encryption

    Phiên bản 2.0 thêm 4 đặc trưng kháng-evasion vào phân phối giả lập.
    Phiên bản 3.0 thêm 4 đặc trưng thống kê nâng cao.

    Args:
        n_samples    : Tổng số mẫu (chia đều 50/50 clean/ransom).
        random_state : Seed.
    Returns:
        pd.DataFrame với 19 đặc trưng + nhãn.
    """
    np.random.seed(random_state)
    n = n_samples // 2

    # ── Nhóm 1: Tệp sạch thông thường ────────────────────────────────
    n_comp  = n // 4       # 25% of safe = compressed-clean
    n_plain = n - n_comp   # 75% of safe = regular text/binary

    plain_clean = {
        'entropy_mean':          np.random.normal(4.5,  1.0, n_plain).clip(2.0, 6.5),
        'entropy_std':           np.random.normal(1.2,  0.4, n_plain).clip(0.1, 3.0),
        'entropy_max':           np.random.normal(6.0,  0.8, n_plain).clip(3.0, 7.2),
        'entropy_min':           np.random.normal(2.0,  0.8, n_plain).clip(0.0, 4.0),
        'header_entropy':        np.random.normal(4.0,  1.2, n_plain).clip(1.0, 6.5),
        'overall_entropy':       np.random.normal(4.5,  1.0, n_plain).clip(2.0, 6.5),
        'file_size':             np.random.randint(1_024, 10_000_000, n_plain),
        'has_crypto_api':        np.random.choice([0, 1], n_plain, p=[0.97, 0.03]),
        'write_read_ratio':      np.random.normal(0.25, 0.15, n_plain).clip(0.0, 0.6),
        'extension_changed':     np.random.choice([0, 1], n_plain, p=[0.99, 0.01]),
        'high_entropy_ratio':    np.random.normal(0.08, 0.08, n_plain).clip(0.0, 0.35),
        'null_block_ratio':      np.random.normal(0.05, 0.05, n_plain).clip(0.0, 0.3),
        'bimodal_score':         np.random.normal(0.02, 0.02, n_plain).clip(0.0, 0.1),
        'entropy_spread':        np.random.normal(2.8,  1.0, n_plain).clip(0.5, 5.5),
        'is_compressed_format':  np.zeros(n_plain, dtype=int),
        'chi_square_score':      np.random.normal(0.15, 0.10, n_plain).clip(0.01, 0.80),
        'byte_autocorrelation':  np.random.normal(0.45, 0.20, n_plain).clip(0.0,  0.90),
        'monte_carlo_pi_err':    np.random.normal(0.22, 0.12, n_plain).clip(0.02, 0.90),
        'header_body_contrast':  np.random.normal(0.50, 0.30, n_plain).clip(0.0,  2.50),
        'label':                 np.zeros(n_plain, dtype=int),
    }

    # ── Nhóm 2: Tệp nén/media hợp pháp ──────────────────────────────
    # Entropy cao ~7.7 nhưng KHÔNG phải ransomware
    # Phân biệt qua: write_read_ratio thấp, is_compressed_format=1, extension_changed=0
    compressed_clean = {
        'entropy_mean':         np.random.normal(7.70, 0.25, n_comp).clip(6.8, 8.0),
        'entropy_std':          np.random.normal(0.40, 0.20, n_comp).clip(0.05, 1.5),
        'entropy_max':          np.random.normal(7.90, 0.10, n_comp).clip(7.2, 8.0),
        'entropy_min':          np.random.normal(6.50, 0.80, n_comp).clip(3.0, 7.8),
        'header_entropy':       np.random.normal(7.20, 0.50, n_comp).clip(4.0, 8.0),
        'overall_entropy':      np.random.normal(7.70, 0.25, n_comp).clip(6.8, 8.0),
        'file_size':            np.random.randint(4_096, 50_000_000, n_comp),
        'has_crypto_api':       np.zeros(n_comp, dtype=int),
        'write_read_ratio':     np.random.normal(0.10, 0.06, n_comp).clip(0.0, 0.25),
        'extension_changed':    np.zeros(n_comp, dtype=int),
        'high_entropy_ratio':   np.random.normal(0.82, 0.12, n_comp).clip(0.5, 1.0),
        'null_block_ratio':     np.random.normal(0.03, 0.03, n_comp).clip(0.0, 0.15),
        'bimodal_score':        np.random.normal(0.02, 0.02, n_comp).clip(0.0, 0.1),
        'entropy_spread':        np.random.normal(1.20, 0.60, n_comp).clip(0.1, 3.5),
        'is_compressed_format':  np.ones(n_comp, dtype=int),
        'chi_square_score':      np.random.normal(0.008, 0.005, n_comp).clip(0.001, 0.030),
        'byte_autocorrelation':  np.random.normal(0.05,  0.05,  n_comp).clip(0.0,   0.25),
        'monte_carlo_pi_err':    np.random.normal(0.04,  0.03,  n_comp).clip(0.001, 0.18),
        'header_body_contrast':  np.random.normal(1.50,  0.80,  n_comp).clip(0.30,  4.00),
        'label':                 np.zeros(n_comp, dtype=int),
    }

    # ── Nhóm 3: Ransomware toàn bộ (AES full-encryption) ─────────────
    n_full        = int(n * 0.7)
    n_intermittent = n - n_full

    ransomware = {
        'entropy_mean':         np.random.normal(7.80, 0.15, n_full).clip(7.0, 8.0),
        'entropy_std':          np.random.normal(0.25, 0.10, n_full).clip(0.0, 0.8),
        'entropy_max':          np.random.normal(7.95, 0.05, n_full).clip(7.5, 8.0),
        'entropy_min':          np.random.normal(7.55, 0.20, n_full).clip(6.5, 8.0),
        'header_entropy':       np.random.normal(7.85, 0.10, n_full).clip(7.0, 8.0),
        'overall_entropy':      np.random.normal(7.80, 0.15, n_full).clip(7.0, 8.0),
        'file_size':            np.random.randint(1_024, 10_000_000, n_full),
        'has_crypto_api':       np.random.choice([0, 1], n_full, p=[0.05, 0.95]),
        'write_read_ratio':     np.random.normal(0.88, 0.10, n_full).clip(0.55, 1.0),
        'extension_changed':    np.random.choice([0, 1], n_full, p=[0.10, 0.90]),
        'high_entropy_ratio':   np.random.normal(0.93, 0.06, n_full).clip(0.7, 1.0),
        'null_block_ratio':     np.random.normal(0.01, 0.01, n_full).clip(0.0, 0.08),
        'bimodal_score':        np.random.normal(0.01, 0.01, n_full).clip(0.0, 0.05),
        'entropy_spread':        np.random.normal(0.35, 0.18, n_full).clip(0.0, 1.2),
        'is_compressed_format':  np.zeros(n_full, dtype=int),
        'chi_square_score':      np.random.normal(0.004, 0.002, n_full).clip(0.001, 0.012),
        'byte_autocorrelation':  np.random.normal(0.005, 0.015, n_full).clip(-0.05, 0.06),
        'monte_carlo_pi_err':    np.random.normal(0.015, 0.015, n_full).clip(0.001, 0.10),
        'header_body_contrast':  np.random.normal(0.10,  0.10,  n_full).clip(0.0,   0.45),
        'label':                 np.ones(n_full, dtype=int),
    }

    # Evasion: 10% ransomware giả lập null-byte padding
    evasion_mask = np.random.rand(n_full) < 0.10
    ransomware['null_block_ratio'][evasion_mask] = \
        np.random.normal(0.40, 0.10, evasion_mask.sum()).clip(0.3, 0.7)
    ransomware['high_entropy_ratio'][evasion_mask] *= 0.5
    ransomware['bimodal_score'][evasion_mask] = \
        np.random.normal(0.25, 0.10, evasion_mask.sum()).clip(0.1, 0.5)

    # ── Nhóm 4: Ransomware ngắt quãng (Intermittent Encryption) ──────
    advanced_ransomware = {
        'entropy_mean':         np.random.normal(6.50, 0.50, n_intermittent).clip(5.0, 7.5),
        'entropy_std':          np.random.normal(2.50, 0.50, n_intermittent).clip(1.5, 3.5),
        'entropy_max':          np.random.normal(7.90, 0.10, n_intermittent).clip(7.5, 8.0),
        'entropy_min':          np.random.normal(3.50, 1.00, n_intermittent).clip(1.0, 5.0),
        'header_entropy':       np.random.normal(7.85, 0.15, n_intermittent).clip(7.0, 8.0),
        'overall_entropy':      np.random.normal(6.50, 0.50, n_intermittent).clip(5.0, 7.5),
        'file_size':            np.random.randint(5_000_000, 50_000_000, n_intermittent),
        'has_crypto_api':       np.random.choice([0, 1], n_intermittent, p=[0.20, 0.80]),
        'write_read_ratio':     np.random.normal(0.60, 0.15, n_intermittent).clip(0.3, 0.8),
        'extension_changed':    np.random.choice([0, 1], n_intermittent, p=[0.10, 0.90]),
        'high_entropy_ratio':   np.random.normal(0.40, 0.15, n_intermittent).clip(0.1, 0.7),
        'null_block_ratio':     np.random.normal(0.01, 0.01, n_intermittent).clip(0.0, 0.05),
        'bimodal_score':        np.random.normal(0.60, 0.15, n_intermittent).clip(0.4, 0.9),
        'entropy_spread':       np.random.normal(4.50, 0.50, n_intermittent).clip(3.5, 6.0),
        'is_compressed_format': np.zeros(n_intermittent, dtype=int),
        'chi_square_score':     np.random.normal(0.050, 0.020, n_intermittent).clip(0.010, 0.150),
        'byte_autocorrelation': np.random.normal(0.150, 0.050, n_intermittent).clip(0.01, 0.30),
        'monte_carlo_pi_err':   np.random.normal(0.080, 0.020, n_intermittent).clip(0.010, 0.20),
        'header_body_contrast': np.random.normal(1.20, 0.30, n_intermittent).clip(0.5, 2.0),
        'label':                np.ones(n_intermittent, dtype=int),
    }

    df = pd.concat([
        pd.DataFrame(plain_clean),
        pd.DataFrame(compressed_clean),
        pd.DataFrame(ransomware),
        pd.DataFrame(advanced_ransomware),
    ], ignore_index=True)
    return df.sample(frac=1, random_state=random_state).reset_index(drop=True)


# ─────────────────────────────────────────────────────────────────────────────
# Nạp / tạo dataset
# ─────────────────────────────────────────────────────────────────────────────

def load_or_create_dataset(new_samples: int = NEW_SAMPLES,
                           dataset_path: str = DATASET_PATH) -> pd.DataFrame:
    """
    Nạp dataset tích lũy từ file CSV nếu tồn tại, sau đó sinh thêm
    `new_samples` mẫu mới và gộp vào (accumulate).

    Tự động phát hiện thay đổi schema (thêm cột v3.0) và bỏ qua CSV cũ
    nếu schema không khớp, tránh dữ liệu nhiễm độc model mới.

    Args:
        new_samples  : Số mẫu mới sinh thêm mỗi lần chạy.
        dataset_path : Đường dẫn file CSV lưu dataset.
    Returns:
        pd.DataFrame: Dataset tổng hợp đã gộp.
    """
    seed   = _random.randint(0, 99999)
    df_new = generate_simulated_dataset(n_samples=new_samples, random_state=seed)

    if os.path.exists(dataset_path):
        df_old = pd.read_csv(dataset_path)
        missing_cols = set(FEATURE_COLUMNS) - set(df_old.columns)
        extra_cols   = set(df_old.columns) - set(df_new.columns) - {'label'}
        if missing_cols or extra_cols:
            print(f"  [DATASET] Schema thay đổi (missing={missing_cols}) —"
                  " bỏ qua CSV cũ, tạo dataset mới sạch.")
            df_combined = df_new
        else:
            df_combined = pd.concat([df_old, df_new], ignore_index=True)
            print(f"  [DATASET] Tải {len(df_old):,} mẫu cũ từ '{dataset_path}'")
            print(f"  [DATASET] Sinh thêm {len(df_new):,} mẫu mới (seed={seed})")
            print(f"  [DATASET] Tổng cộng: {len(df_combined):,} mẫu")
    else:
        df_combined = df_new
        print(f"  [DATASET] Khởi tạo dataset mới với {len(df_combined):,} mẫu (seed={seed})")

    df_combined.to_csv(dataset_path, index=False)
    print(f"  [DATASET] Đã lưu dataset → '{dataset_path}'")
    return df_combined
