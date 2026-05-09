"""
core/entropy.py
===============
MODULE 1 — Tính toán Shannon Entropy (phiên bản tối ưu v2.0 + v3.0)

Hàm công khai:
  - calculate_shannon_entropy(data)   → float  [0.0, 8.0]
  - extract_entropy_features(data)    → dict   15 đặc trưng
  - demo_entropy_calculation()        → in minh họa ra stdout

Hàm nội bộ:
  - _byte_histogram(data)             → np.ndarray (256,)
  - _read_file_safe(filepath, ...)    → bytes | None
"""

import mmap
from pathlib import Path

import numpy as np
from scipy.stats import entropy as scipy_entropy

# ── Cấu hình ──────────────────────────────────────────────────────────────────
CHUNK_SIZE = 4 * 1024 * 1024   # 4 MB — đọc mmap từng khối, không OOM
BLOCK_SIZE = 4096               # 4 KB blocks cho block-entropy analysis


# ─────────────────────────────────────────────────────────────────────────────
# Histogram nội bộ
# ─────────────────────────────────────────────────────────────────────────────

def _byte_histogram(data: bytes) -> np.ndarray:
    """
    Tính histogram tần suất 256 giá trị byte dùng np.bincount (C-extension).

    Tại sao nhanh hơn?
      - np.frombuffer: zero-copy view bytes → uint8 array, không cấp phát bộ nhớ mới
      - np.bincount: thuật toán C, single-pass O(n), không có GIL bottleneck

    So sánh tốc độ (file 10 MB):
      Python for-loop   : ~8,000 ms   (v1.0)
      np.bincount       :    ~15 ms   (v2.0 — ~533x nhanh hơn)

    Args:
        data (bytes): Nội dung binary.
    Returns:
        np.ndarray shape (256,) dtype int64: số lần xuất hiện mỗi byte.
    """
    arr = np.frombuffer(data, dtype=np.uint8)
    return np.bincount(arr, minlength=256).astype(np.int64)


# ─────────────────────────────────────────────────────────────────────────────
# Shannon Entropy
# ─────────────────────────────────────────────────────────────────────────────

def calculate_shannon_entropy(data: bytes) -> float:
    """
    Tính Shannon Entropy của một chuỗi bytes.

    Công thức:
        H(X) = -Σ P(i) * log2(P(i))   với i ∈ {0, 1, ..., 255}

    Phiên bản 2.0: dùng np.bincount + scipy.stats.entropy (C backend).
    Kết quả giống hệt v1.0 nhưng nhanh hơn ~500x.

    Args:
        data (bytes): Dữ liệu nhị phân cần phân tích.
    Returns:
        float: Giá trị entropy trong khoảng [0.0, 8.0].
    """
    if not data:
        return 0.0
    # NOTE: scipy.stats.entropy đúng nhưng có overhead lớn khi gọi cực nhiều lần.
    # Ở pipeline này (block-entropy), ta ưu tiên phiên bản numpy thuần nhanh hơn.
    counts = _byte_histogram(data).astype(np.float64)
    total = float(np.sum(counts))
    if total <= 0.0:
        return 0.0
    p = counts[counts > 0.0] / total
    return float(-np.sum(p * np.log2(p)))


# ─────────────────────────────────────────────────────────────────────────────
# Đọc file an toàn
# ─────────────────────────────────────────────────────────────────────────────

def _read_file_safe(filepath: Path,
                    max_bytes: int | None = None) -> bytes | None:
    """
    Đọc file an toàn: Ưu tiên mmap cho file lớn, dùng f.read() cho file nhỏ
    để tránh lỗi Sharing Violation (đang bị mở bởi app khác) trên Windows.
    """
    try:
        size = filepath.stat().st_size
        if size == 0:
            return b''
            
        read_size = min(size, max_bytes) if max_bytes else size
        
        # CHIẾN THUẬT: 
        # Nếu file nhỏ (< 10MB), đọc truyền thống f.read() sẽ tránh được lock của mmap
        if size < 10 * 1024 * 1024:
            with open(filepath, 'rb') as f:
                return f.read(read_size)
        
        # Nếu file lớn, dùng mmap để bảo vệ RAM (OOM)
        with open(filepath, 'rb') as f:
            # Tham số access=mmap.ACCESS_READ đôi khi vẫn bị Windows chặn nếu file đang write
            with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
                return bytes(mm[:read_size])
                
    except (PermissionError, OSError, ValueError):
        # Fallback cuối cùng: Cố gắng đọc bằng open thông thường nếu mmap thất bại
        try:
            with open(filepath, 'rb') as f:
                return f.read(max_bytes) if max_bytes else f.read()
        except:
            return None


# ─────────────────────────────────────────────────────────────────────────────
# Vector đặc trưng entropy
# ─────────────────────────────────────────────────────────────────────────────

def extract_entropy_features(data: bytes,
                             block_size: int = BLOCK_SIZE) -> dict:
    """
    Trích xuất vector đặc trưng entropy đầy đủ từ dữ liệu nhị phân.

    Phiên bản 2.0 thêm 4 đặc trưng kháng-evasion:
      - high_entropy_ratio : % block có H > 7.0 → detect selective encryption
      - null_block_ratio   : % block có H < 0.5 → detect null-byte padding evasion
      - bimodal_score      : phát hiện interleaved encrypted+null blocks
      - entropy_spread     : H_p90 - H_p10 → phân tán phân phối entropy

    Phiên bản 3.0 thêm 4 đặc trưng thống kê nâng cao:
      - chi_square_score      : đo độ đồng đều byte (AES-CTR → thấp)
      - byte_autocorrelation  : tương quan byte liền kề (random → ~0)
      - monte_carlo_pi_err    : ước lượng Pi bằng cặp byte
      - header_body_contrast  : ransomware mã hóa cả header → contrast ≈ 0

    Args:
        data       : Nội dung nhị phân của tệp.
        block_size : Kích thước mỗi block (bytes), mặc định 4096.
    Returns:
        dict: 15 đặc trưng entropy đầy đủ.
    """
    zeros = {k: 0.0 for k in [
        'entropy_mean', 'entropy_std', 'entropy_max', 'entropy_min',
        'header_entropy', 'overall_entropy', 'file_size',
        'high_entropy_ratio', 'null_block_ratio',
        'bimodal_score', 'entropy_spread',
        'chi_square_score', 'byte_autocorrelation',
        'monte_carlo_pi_err', 'header_body_contrast',
    ]}
    if not data:
        return zeros

    # ── Entropy toàn tệp ──────────────────────────────────────────────
    overall_entropy = calculate_shannon_entropy(data)

    # ── Entropy từng block ────────────────────────────────────────────
    block_entropies: list[float] = []
    for i in range(0, len(data), block_size):
        blk = data[i:i + block_size]
        if blk:
            block_entropies.append(calculate_shannon_entropy(blk))

    be = np.array(block_entropies, dtype=np.float64)

    # ── Entropy 512 bytes đầu (header region) ─────────────────────────
    header_bytes = data[:512]
    header_entropy = (
        calculate_shannon_entropy(header_bytes)
        if len(header_bytes) >= 512
        else overall_entropy
    )

    # ── 4 đặc trưng kháng-evasion ─────────────────────────────────────
    high_entropy_ratio = float(np.mean(be > 7.0))
    null_block_ratio   = float(np.mean(be < 0.5))
    bimodal_score      = float(np.mean(be > 6.5) * np.mean(be < 1.0)) * 10

    if len(be) >= 2:
        p10 = float(np.percentile(be, 10))
        p90 = float(np.percentile(be, 90))
        entropy_spread = p90 - p10
    else:
        entropy_spread = 0.0

    # ── v3.0: 4 đặc trưng thống kê nâng cao ──────────────────────────
    sample = data[:min(len(data), 65536)]
    arr    = np.frombuffer(sample, dtype=np.uint8)

    # 1. Chi-square score
    counts_arr = np.bincount(arr, minlength=256).astype(float)
    expected_b = max(len(arr) / 256.0, 1e-9)
    chi_sq_raw = float(np.sum((counts_arr - expected_b) ** 2 / expected_b))
    chi_square_score = chi_sq_raw / max(len(arr), 1)

    # 2. Byte autocorrelation at lag-1
    arr_f    = arr.astype(np.float64)
    arr_norm = arr_f - arr_f.mean()
    std_val  = arr_norm.std()
    if std_val > 1e-9 and len(arr_norm) >= 2:
        byte_autocorrelation = float(
            np.mean(arr_norm[:-1] * arr_norm[1:]) / (std_val ** 2)
        )
    else:
        byte_autocorrelation = 0.0

    # 3. Monte Carlo Pi estimation error
    if len(arr) >= 4:
        n_pairs = len(arr) // 2
        x_vals  = arr[:n_pairs * 2:2].astype(np.float64) / 255.0
        y_vals  = arr[1:n_pairs * 2:2].astype(np.float64) / 255.0
        inside  = float(np.sum(x_vals ** 2 + y_vals ** 2 <= 1.0))
        pi_est  = 4.0 * inside / n_pairs
        monte_carlo_pi_err = abs(pi_est - np.pi)
    else:
        monte_carlo_pi_err = 1.0

    # 4. Header vs Body entropy contrast
    if len(data) > 512:
        hdr_h  = calculate_shannon_entropy(data[:512])
        body_h = calculate_shannon_entropy(data[512:min(len(data), 65536)])
        header_body_contrast = abs(hdr_h - body_h)
    else:
        header_body_contrast = 0.0

    return {
        'entropy_mean':          float(np.mean(be)),
        'entropy_std':           float(np.std(be)),
        'entropy_max':           float(np.max(be)),
        'entropy_min':           float(np.min(be)),
        'header_entropy':        header_entropy,
        'overall_entropy':       overall_entropy,
        'file_size':             len(data),
        'high_entropy_ratio':    high_entropy_ratio,
        'null_block_ratio':      null_block_ratio,
        'bimodal_score':         bimodal_score,
        'entropy_spread':        entropy_spread,
        # v3.0 advanced
        'chi_square_score':      chi_square_score,
        'byte_autocorrelation':  byte_autocorrelation,
        'monte_carlo_pi_err':    monte_carlo_pi_err,
        'header_body_contrast':  header_body_contrast,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Demo
# ─────────────────────────────────────────────────────────────────────────────

def demo_entropy_calculation():
    """Minh họa tính entropy trên dữ liệu mẫu (v2.0: dùng engine mới)."""
    print("\n[DEMO] Tính Shannon Entropy trên dữ liệu mẫu (engine v2.0):")
    print("-" * 62)

    uniform_data = bytes([0x41] * 1000)
    null_data    = bytes([0x00] * 1000)
    text_data    = b"Hello World! This is a normal text file. " * 25
    random_data  = bytes(np.random.randint(0, 256, 1000, dtype=np.uint8))

    samples = [
        ("Dữ liệu đồng nhất (toàn 'A')",       uniform_data),
        ("Null bytes (toàn 0x00 — evasion?)",    null_data),
        ("Văn bản tiếng Anh thông thường",       text_data),
        ("Dữ liệu ngẫu nhiên (giả lập mã hóa)", random_data),
    ]

    for name, data in samples:
        h = calculate_shannon_entropy(data)
        bar = '█' * int(h * 5)
        print(f"  {name:<44s}: H = {h:.4f}  {bar}")
