"""
core/crypto_family_features.py
================================
Đặc trưng bổ sung cho tầng ML “crypto family” (nhanh, giới hạn đọc tối đa max_scan).
"""

from __future__ import annotations

import numpy as np

from core.entropy import BLOCK_SIZE, calculate_shannon_entropy


def _block_entropy_series(data: bytes, block_size: int = BLOCK_SIZE) -> np.ndarray:
    xs: list[float] = []
    for i in range(0, len(data), block_size):
        blk = data[i : i + block_size]
        if blk:
            xs.append(calculate_shannon_entropy(blk))
    return np.array(xs, dtype=np.float64)


def _autocorr_peak(arr: np.ndarray, lag_min: int, lag_max: int) -> float:
    """Tìm đỉnh |ρ| Pearson trên các lag — XOR khóa chu kỳ thường nổi tại một lag cụ thể."""
    if len(arr) < lag_max + 128:
        return 0.0
    xs = arr[:8192].astype(np.float64)
    best = 0.0
    up = min(lag_max + 1, len(xs) // 2)
    for lag in range(lag_min, up):
        a = xs[:-lag]
        b = xs[lag:]
        if len(a) < 48:
            break
        a = a - a.mean()
        b = b - b.mean()
        den = np.linalg.norm(a) * np.linalg.norm(b) + 1e-12
        c = abs(float(np.dot(a, b)) / den)
        if c > best:
            best = c
    return float(min(best, 1.0))


def extract_crypto_extended_features(data: bytes, max_scan: int = 262_144) -> dict:
    """
    Trích feature mở rộng:
      - bigram_concentration: độ lệch bigram so với uniform (cao → có cấu trúc / XOR yếu)
      - fft_high_band_ratio: năng lượng dải tần cao trên chuỗi entropy block
      - high_entropy_run_max: run dài nhất các block có H>7 normalize theo số block
      - high_entropy_run_mean: độ dài run trung bình
      - autocorr_peak: cực đại |tự tương quan| ở lag 2–128 trên chunk byte
      - entropy_block_peak_gap: max–min của entropy từng block / 8.0 · phản ánh chỗ plaintext / chỗ ciphertext
      - byte_mass_top10: khối lượng tần suất trong 10 bin cao nhất · XOR key ngắn thường tăng
    """
    out = {
        "bigram_concentration": 0.0,
        "fft_high_band_ratio": 0.0,
        "high_entropy_run_max": 0.0,
        "high_entropy_run_mean": 0.0,
        "autocorr_peak": 0.0,
        "entropy_block_peak_gap": 0.0,
        "byte_mass_top10": 0.0,
        # Length/structure cues (rẻ, giúp tách AES-like vs stream-like)
        "len_mod16": 0.0,
        "len_is_multiple_16": 0.0,
    }
    n = len(data) if data else 0
    if n > 0:
        out["len_mod16"] = float((n % 16) / 15.0)
        out["len_is_multiple_16"] = 1.0 if (n % 16) == 0 else 0.0
    sample = data[: min(len(data), max_scan)] if data else b""
    if len(sample) < 64:
        return out

    # Giới hạn chunk byte để tránh tính toán quá nặng khi batch-train.
    # (Đặc biệt bigram trên 65k bytes sẽ rất tốn CPU nếu lặp nhiều mẫu.)
    arr = np.frombuffer(sample[: min(len(sample), 32_768)], dtype=np.uint8)
    bh = np.bincount(arr, minlength=256).astype(np.float64)
    fp = bh / max(float(len(arr)), 1.0)
    out["byte_mass_top10"] = float(np.sort(fp)[-10:].sum())

    if len(arr) >= 3:
        pairs = arr[:-1].astype(np.uint32) * 256 + arr[1:]
        # Sampling để giảm chi phí: lấy ~4096 bigram đại diện.
        if len(pairs) > 4096:
            step = max(int(len(pairs) // 4096), 1)
            pairs = pairs[::step][:4096]
        # Tránh np.bincount(minlength=65536) (alloc lớn), dùng unique-counts.
        _, cnt = np.unique(pairs, return_counts=True)
        n_pairs = float(len(pairs))
        expected = n_pairs / 65_536.0
        top = float(cnt.max()) if cnt.size else 0.0
        out["bigram_concentration"] = float(
            np.clip((top / max(expected, 1e-9)) / 20.0, 0.0, 1.0)
        )

    out["autocorr_peak"] = _autocorr_peak(arr, 2, min(128, max(96, len(arr) // 3)))

    be = _block_entropy_series(sample)
    k = len(be)
    if k >= 8:
        x = be - np.mean(be)
        spec = np.abs(np.fft.rfft(x))
        if spec.sum() > 1e-12:
            lo, hi = int(len(spec) * 0.25), len(spec)
            hi_e = float(np.sum(spec[lo:hi]))
            out["fft_high_band_ratio"] = float(np.clip(hi_e / float(np.sum(spec)), 0.0, 1.0))

    if k >= 2:
        out["entropy_block_peak_gap"] = float(
            max(0.0, float(np.ptp(be))) / 8.0)
        mask = be > 7.0
        runs: list[int] = []
        i = 0
        while i < k:
            if mask[i]:
                j = i
                while j < k and mask[j]:
                    j += 1
                runs.append(j - i)
                i = j
            else:
                i += 1
        if runs:
            out["high_entropy_run_max"] = float(max(runs) / k)
            out["high_entropy_run_mean"] = float((sum(runs) / len(runs)) / k)

    return out
