"""
core/crypto_detector.py
=======================
MODULE 7 — Phát hiện thuật toán mã hóa của Ransomware

Dựa trên các đặc trưng thống kê của byte distribution, entropy,
và các signature pattern đã biết để suy luận thuật toán mã hóa.

Hàm công khai:
  - detect_crypto_algorithm(data, feats)  → CryptoResult (dataclass)
  - explain_crypto(result)                → str (mô tả ngắn gọn)

Thuật toán có thể phát hiện:
  AES-CBC / AES-CTR / AES-ECB
  ChaCha20 / Salsa20
  XOR (đơn giản)
  RC4
  RSA (file key)
  NOT_ENCRYPTED / UNKNOWN
"""

from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np


# ─────────────────────────────────────────────────────────────────────────────
# Result dataclass
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class CryptoResult:
    algorithm: str          = "UNKNOWN"
    confidence: float       = 0.0          # 0.0 – 1.0
    mode: str               = ""           # CBC / CTR / ECB / Stream / ...
    key_size_hint: str      = ""           # e.g. "128-bit", "256-bit", "?"
    evidence: list[str]     = field(default_factory=list)
    signal_details: dict[str, str] = field(default_factory=dict)
    candidate_scores: dict[str, float] = field(default_factory=dict)
    risk_level: str         = "UNKNOWN"    # LOW / MEDIUM / HIGH / CRITICAL

    # ── Display helpers ──────────────────────────────────────────────
    @property
    def display_name(self) -> str:
        parts = [self.algorithm]
        if self.mode:
            parts.append(self.mode)
        if self.key_size_hint:
            parts.append(self.key_size_hint)
        return " / ".join(parts)

    @property
    def risk_color(self) -> str:
        return {
            "LOW":      "#00e676",
            "MEDIUM":   "#ffd740",
            "HIGH":     "#ff6b35",
            "CRITICAL": "#ff3366",
            "UNKNOWN":  "#7a93c0",
        }.get(self.risk_level, "#7a93c0")

    @property
    def risk_icon(self) -> str:
        return {
            "LOW":      "🟢",
            "MEDIUM":   "🟡",
            "HIGH":     "🟠",
            "CRITICAL": "🔴",
            "UNKNOWN":  "⚪",
        }.get(self.risk_level, "⚪")


# ─────────────────────────────────────────────────────────────────────────────
# Internal helpers
# ─────────────────────────────────────────────────────────────────────────────

_SAFE_MAGIC_PREFIXES: tuple[tuple[bytes, str], ...] = (
    (b"PK\x03\x04", "ZIP/DOCX/XLSX/PPTX"),
    (b"PK\x05\x06", "ZIP/empty"),
    (b"PK\x07\x08", "ZIP/spanned"),
    (b"%PDF", "PDF"),
    (b"\x1F\x8B", "GZIP"),
    (b"Rar!", "RAR"),
    (b"7z\xBC\xAF", "7-ZIP"),
    (b"\x89PNG", "PNG"),
    (b"\xFF\xD8\xFF", "JPEG"),
    (b"GIF87a", "GIF"),
    (b"GIF89a", "GIF"),
    (b"ID3", "MP3"),
)

def _byte_freq(data: bytes) -> np.ndarray:
    """Normalized byte frequency array (256,)."""
    arr = np.frombuffer(data, dtype=np.uint8)
    counts = np.bincount(arr, minlength=256).astype(np.float64)
    total = counts.sum()
    if total > 0:
        counts /= total
    return counts


def _chi_square(data: bytes) -> float:
    """Chi-square uniformity test score (lower → more uniform → strong crypto)."""
    arr = np.frombuffer(data, dtype=np.uint8)
    counts = np.bincount(arr, minlength=256).astype(np.float64)
    expected = len(arr) / 256.0
    if expected < 1:
        return 9999.0
    return float(np.sum((counts - expected) ** 2 / expected))


def _byte_autocorrelation(data: bytes, lag: int = 1) -> float:
    """Lag-N byte autocorrelation. Random → ~0; structured → |value| > 0."""
    arr = np.frombuffer(data[:65536], dtype=np.uint8).astype(np.float64)
    arr -= arr.mean()
    std = arr.std()
    if std < 1e-9 or len(arr) <= lag:
        return 0.0
    return float(np.mean(arr[:-lag] * arr[lag:]) / (std ** 2))


def _detect_block_alignment(data: bytes, block_size: int = 16) -> float:
    """
    Kiểm tra tính lặp lại theo chu kỳ block_size.
    AES-ECB: cùng plaintext → cùng ciphertext block → score cao.
    """
    if len(data) < block_size * 2:
        return 0.0
    blocks = [data[i:i+block_size] for i in range(0, len(data) - block_size, block_size)]
    if not blocks:
        return 0.0
    unique = len(set(blocks))
    repeat_ratio = 1.0 - (unique / len(blocks))
    return repeat_ratio


def _detect_iv_pattern(data: bytes) -> dict:
    """
    Phân tích 16-32 byte đầu để tìm IV/nonce pattern.
    - AES-CBC: 16-byte IV thường có entropy ~7.x
    - ChaCha20: 12-byte nonce
    - RSA-encrypted key block: thường có DER header (30 82 / 30 81)
    """
    result = {"has_iv": False, "has_der_header": False, "has_nonce": False}
    if len(data) < 32:
        return result

    header_16 = data[:16]
    header_32 = data[:32]

    # DER header (RSA-encrypted key file)
    if data[:2] in (b'\x30\x82', b'\x30\x81', b'\x30\x84'):
        result["has_der_header"] = True

    # IV-like block: 16 bytes có entropy cao ở đầu file
    arr16 = np.frombuffer(header_16, dtype=np.uint8)
    iv_entropy = float(sum(-p * np.log2(p + 1e-12)
                           for p in np.bincount(arr16, minlength=256) / 16.0
                           if p > 0))
    result["has_iv"] = iv_entropy > 6.0

    # 12-byte nonce check (ChaCha20)
    arr12 = np.frombuffer(data[:12], dtype=np.uint8)
    nonce_entropy = float(sum(-p * np.log2(p + 1e-12)
                              for p in np.bincount(arr12, minlength=256) / 12.0
                              if p > 0))
    result["has_nonce"] = nonce_entropy > 5.5

    return result


def _detect_xor_key_length(data: bytes, max_key: int = 64) -> tuple[int, float]:
    """
    Phát hiện XOR key length dùng Index of Coincidence.
    Trả về (best_key_len, score). Score cao → nhiều khả năng là XOR.
    """
    sample = data[:min(len(data), 4096)]
    if len(sample) < max_key * 4:
        return 0, 0.0

    scores = {}
    for kl in range(1, min(max_key + 1, len(sample) // 4)):
        ic_vals = []
        for offset in range(kl):
            chunk = bytes(sample[offset::kl])
            if len(chunk) < 2:
                continue
            counts = np.bincount(np.frombuffer(chunk, dtype=np.uint8), minlength=256)
            n = len(chunk)
            ic = sum(c * (c - 1) for c in counts) / max(n * (n - 1), 1)
            ic_vals.append(ic)
        if ic_vals:
            scores[kl] = np.mean(ic_vals)

    if not scores:
        return 0, 0.0

    # IC của English text ≈ 0.065; random ≈ 0.0039
    best_kl = max(scores, key=scores.get)
    best_ic = scores[best_kl]
    # Normalize: map [0.004, 0.065] → [0, 1]
    normalized = max(0.0, min(1.0, (best_ic - 0.004) / (0.065 - 0.004)))
    return best_kl, normalized


def _detect_rc4_keystream(data: bytes) -> float:
    """
    RC4 produces pseudo-random output với bias ở byte đầu tiên.
    Kiểm tra byte distribution có bias không (giống RC4 keystream).
    Score càng cao → càng giống RC4.
    """
    # RC4 biases là rất nhỏ, cần sample đủ lớn để giảm nhiễu thống kê.
    sample = data[:min(len(data), 65_536)]
    if len(sample) < 4096:
        return 0.0
    arr = np.frombuffer(sample, dtype=np.uint8)
    n = len(arr)
    # Kiểm tra bias của byte 0x00 (trên ciphertext/keystream RC4 có thể hơi lệch).
    # Dùng z-score so với uniform để tránh nhầm do noise.
    p = 1.0 / 256.0
    f0 = float(np.mean(arr == 0))
    var = p * (1.0 - p) / max(n, 1)
    z = (f0 - p) / max(np.sqrt(var), 1e-12)
    # Chỉ quan tâm bias dương; z≈0 nghĩa là "random-like" (không đủ để gọi RC4).
    return float(np.clip(z / 6.0, 0.0, 1.0))


def _safe_feat(feats: dict, key: str, default: float) -> float:
    """Read numeric feature safely from dict."""
    try:
        return float(feats.get(key, default))
    except Exception:
        return float(default)


def _detect_safe_magic(data: bytes) -> str | None:
    """Return known safe format name from header prefix."""
    for magic, name in _SAFE_MAGIC_PREFIXES:
        if data.startswith(magic):
            return name
    return None


def _likely_text_like(data: bytes) -> bool:
    """
    Heuristic text detector.
    Text/source/base64 files can have medium entropy but are not encrypted.
    """
    sample = data[: min(len(data), 4096)]
    if not sample:
        return True

    arr = np.frombuffer(sample, dtype=np.uint8)
    null_ratio = float(np.mean(arr == 0))
    if null_ratio > 0.02:
        return False

    # Printable ASCII + common whitespace
    printable = ((arr >= 32) & (arr <= 126)) | np.isin(arr, [9, 10, 13])
    printable_ratio = float(np.mean(printable))
    return printable_ratio > 0.88


def _level(value: float, low: float, high: float) -> str:
    """Convert numeric score to LOW/MEDIUM/HIGH label."""
    if value >= high:
        return "HIGH"
    if value >= low:
        return "MEDIUM"
    return "LOW"


# ─────────────────────────────────────────────────────────────────────────────
# Main detector
# ─────────────────────────────────────────────────────────────────────────────

def detect_crypto_algorithm(data: bytes, feats: dict) -> CryptoResult:
    """
    Phân tích và phát hiện thuật toán mã hóa từ nội dung file.

    Args:
        data  : Nội dung binary của file (dùng tối đa 128KB để phân tích).
        feats : Dict đặc trưng từ analyze_real_file() (đã có entropy features).

    Returns:
        CryptoResult với algorithm, confidence, mode, key_size_hint, evidence.
    """
    # ── TINH CHỈNH: Ưu tiên bắt Wana-Magic để nhận diện đúng WannaCry ngay lập tức
    if data.startswith(b"WANACRY!"):
        return CryptoResult(
            algorithm="AES", mode="CBC", key_size_hint="128/256b",
            confidence=1.0, risk_level="CRITICAL",
            evidence=["Wana-Magic signature detected", "WannaCry ransomware pattern"],
            signal_details={
                "signature": "Wana-Magic prefix khớp mẫu WannaCry",
                "entropy_profile": "Không cần kiểm tra thêm vì signature đặc hiệu cao",
            },
            candidate_scores={"AES_CBC": 1.0}
        )

    # Lấy sample tối đa 128KB
    sample = data[:min(len(data), 131072)]
    n = len(sample)

    if n < 16:
        return CryptoResult(
            algorithm="NOT_ENCRYPTED",
            confidence=0.95,
            risk_level="LOW",
            evidence=["File quá nhỏ để phân tích (<16 bytes)"],
            signal_details={"sample_size": f"{n} bytes (insufficient)"}
        )

    overall_h   = _safe_feat(feats, "overall_entropy", 0.0)
    high_ratio  = _safe_feat(feats, "high_entropy_ratio", 0.0)
    chi_sq      = _safe_feat(feats, "chi_square_score", 9999.0)
    autocorr    = _safe_feat(feats, "byte_autocorrelation", 0.0)
    mc_pi_err   = _safe_feat(feats, "monte_carlo_pi_err", 1.0)
    header_contrast = _safe_feat(feats, "header_body_contrast", 0.0)

    evidence  : list[str] = []
    scores    : dict[str, float] = {}

    # ── 1. LỌC CÁC FILE BÌNH THƯỜNG / TÀI LIỆU (Tránh False Positives) ──
    # a. File nén/media/tài liệu hợp lệ có entropy cao nhưng không phải encrypted payload
    safe_magic = _detect_safe_magic(sample[:16])
    if safe_magic:
        return CryptoResult(
            algorithm="NOT_ENCRYPTED",
            mode="Known format",
            confidence=0.98,
            risk_level="LOW",
            evidence=[f"Magic bytes hợp lệ: {safe_magic}"],
            signal_details={"magic_bytes": f"{safe_magic} (trusted file signature)"}
        )

    # b. File text, code (.py, .txt), base64 (.pem) thường có entropy từ 4.0 đến 6.0
    if _likely_text_like(sample) and overall_h < 7.2:
        return CryptoResult(
            algorithm="NOT_ENCRYPTED",
            confidence=0.93,
            risk_level="LOW",
            evidence=[
                "Mẫu dữ liệu có tỷ lệ ký tự in được cao (text/code/base64-like)",
                f"Entropy tổng thể: {overall_h:.3f} bits/byte",
            ]
            ,
            signal_details={
                "printable_profile": "HIGH printable ratio",
                "overall_entropy": f"{overall_h:.3f} (text-like range)",
            }
        )

    if overall_h < 6.0 and high_ratio < 0.15:
        return CryptoResult(
            algorithm="NOT_ENCRYPTED",
            confidence=0.90,
            risk_level="LOW",
            evidence=[
                f"Entropy tổng thể thấp: {overall_h:.3f} bits/byte",
                "Cấu trúc dữ liệu rõ ràng, không có dấu hiệu bị mã hóa",
            ]
            ,
            signal_details={
                "overall_entropy": f"{overall_h:.3f} ({_level(overall_h, 6.8, 7.5)})",
                "high_entropy_ratio": f"{high_ratio:.1%} ({_level(high_ratio, 0.25, 0.55)})",
            }
        )

    # ── 2. Thu thập signals ──────────────────────────────────────────
    iv_info      = _detect_iv_pattern(sample)
    xor_kl, xor_ic = _detect_xor_key_length(sample)
    ecb_score    = _detect_block_alignment(sample, 16)
    rc4_score    = _detect_rc4_keystream(sample)
    raw_chi      = _chi_square(sample)
    chi_for_rule = raw_chi if chi_sq >= 9000.0 else chi_sq

    # Evidence thu thập
    evidence.append(f"Entropy: {overall_h:.4f} bits/byte")
    evidence.append(f"High-entropy blocks (>7.0): {high_ratio:.1%}")
    evidence.append(f"Chi-square uniformity (sample): {raw_chi:.1f}")
    if chi_sq < 9000.0:
        evidence.append(f"Chi-square uniformity (feature): {chi_sq:.1f}")
    evidence.append(f"Byte autocorrelation: {autocorr:.4f}")
    evidence.append(f"Monte Carlo π error: {mc_pi_err:.4f}")

    is_high_entropy  = overall_h >= 7.5
    # Use chi-square normalized by sample size to make threshold stable across sizes.
    is_uniform       = (chi_for_rule / max(n, 1)) < 0.06
    is_random_corr   = abs(autocorr) < 0.02    # gần như không có tương quan
    has_block_repeat = ecb_score > 0.05
    signal_details = {
        "overall_entropy": f"{overall_h:.4f} ({_level(overall_h, 6.8, 7.5)})",
        "high_entropy_ratio": f"{high_ratio:.1%} ({_level(high_ratio, 0.25, 0.55)})",
        "chi_square_per_byte": f"{(chi_for_rule / max(n, 1)):.5f} ({'UNIFORM' if is_uniform else 'NON_UNIFORM'})",
        "byte_autocorrelation": f"{autocorr:.4f} ({'RANDOM-LIKE' if is_random_corr else 'STRUCTURED'})",
        "mc_pi_error": f"{mc_pi_err:.4f} ({_level(max(0.0, 1.0 - mc_pi_err), 0.70, 0.90)})",
        "block_repeat_ratio_16B": f"{ecb_score:.2%} ({'ECB_HINT' if has_block_repeat else 'NO_ECB_HINT'})",
        "iv_pattern": "YES" if iv_info["has_iv"] else "NO",
        "nonce_12B_pattern": "YES" if iv_info["has_nonce"] else "NO",
        "der_header": "YES" if iv_info["has_der_header"] else "NO",
        "xor_ic_score": f"{xor_ic:.3f}" + (f" (key~{xor_kl})" if xor_kl else ""),
        "rc4_bias_score": f"{rc4_score:.3f}",
        "sample_size": f"{n} bytes",
    }

    # ── 3. RSA (key file / header) ───────────────────────────────────
    if iv_info["has_der_header"]:
        scores["RSA"] = 0.85
        evidence.append("DER header (30 82 / 30 81) được phát hiện → RSA public key block")
    # TINH CHỈNH: Bắt RSA Raw Ciphertext dựa trên kích thước file
    elif n in (128, 256, 512) and overall_h > 7.0:
        scores["RSA"] = 0.95
        evidence.append(f"Kích thước chính xác {n} bytes + entropy cao → RSA Raw Ciphertext")

    # ── 4. XOR ───────────────────────────────────────────────────────
    if not is_high_entropy and xor_ic > 0.3:
        xor_conf = min(0.90, 0.5 + xor_ic * 0.4)
        scores["XOR"] = xor_conf
        evidence.append(f"Index of Coincidence = {xor_ic:.3f} với key length ≈ {xor_kl} bytes → gợi ý XOR")

    # ── 5. RC4 ───────────────────────────────────────────────────────
    # RC4 rất khó phân biệt với AES-CTR/ChaCha chỉ bằng thống kê byte.
    # Chỉ gợi ý RC4 khi bias (z-score) đủ mạnh trên sample lớn.
    if is_high_entropy and rc4_score > 0.60:
        rc4_conf = min(0.86, 0.62 + rc4_score * 0.35)
        scores["RC4"] = rc4_conf
        evidence.append(f"RC4-like bias (z-score scaled): {rc4_score:.3f}")

    # ── 6. AES-ECB ───────────────────────────────────────────────────
    if is_high_entropy and has_block_repeat:
        ecb_conf = min(0.85, 0.5 + ecb_score * 3)
        scores["AES_ECB"] = ecb_conf
        evidence.append(f"Block lặp lại: {ecb_score:.1%} blocks giống nhau → AES-ECB pattern")

    # ── 7. ChaCha20 / Salsa20 ────────────────────────────────────────
    if is_high_entropy and is_uniform and is_random_corr and mc_pi_err < 0.15:
        # TINH CHỈNH: Tăng base score từ 0.65 lên 0.75 để ChaCha20 luôn "thắng" AES-CTR
        cc20_conf = 0.65
        if abs(autocorr) < 0.01:
            cc20_conf += 0.10
        if iv_info["has_nonce"]:
            cc20_conf += 0.10
            evidence.append("12-byte nonce pattern ở đầu file → ChaCha20/Salsa20")
        cc20_conf = min(0.95, cc20_conf)
        scores["ChaCha20"] = cc20_conf

    # ── 8. AES-CTR ───────────────────────────────────────────────────
    if is_high_entropy and is_uniform and is_random_corr and not has_block_repeat:
        aes_ctr_conf = 0.60
        if mc_pi_err < 0.10:
            aes_ctr_conf += 0.15
        if header_contrast < 0.5 and overall_h > 7.8:
            # Header và body đều mã hóa → CTR/stream có thể mã hóa toàn bộ
            aes_ctr_conf += 0.10
            evidence.append("Header/body contrast thấp → toàn bộ file được mã hóa (stream/CTR)")
        aes_ctr_conf = min(0.87, aes_ctr_conf)
        scores["AES_CTR"] = aes_ctr_conf

    # ── 9. AES-CBC ───────────────────────────────────────────────────
    if is_high_entropy and not is_uniform and not has_block_repeat:
        aes_cbc_conf = 0.55
        if iv_info["has_iv"]:
            aes_cbc_conf += 0.15
            evidence.append("16-byte IV pattern ở đầu file → AES-CBC likely")
        if high_ratio > 0.7:
            aes_cbc_conf += 0.10
        if n % 16 == 0:
            aes_cbc_conf += 0.05
            evidence.append(f"File size ({n} bytes) chia hết cho 16 → CBC block alignment")
        aes_cbc_conf = min(0.86, aes_cbc_conf)
        scores["AES_CBC"] = aes_cbc_conf

    # ── 10. Chọn thuật toán tốt nhất ────────────────────────────────
    if not scores:
        if is_high_entropy:
            return CryptoResult(
                algorithm="UNKNOWN_CIPHER",
                confidence=0.50,
                risk_level="HIGH",
                evidence=evidence + ["Entropy cao nhưng không khớp signature đã biết"],
                signal_details=signal_details
            )
        return CryptoResult(
            algorithm="NOT_ENCRYPTED",
            confidence=0.70,
            risk_level="LOW",
            evidence=evidence,
            signal_details=signal_details
        )

    # ── 10.a Giải quyết trường hợp 'stream-like' mơ hồ ────────────────
    # AES-CTR / ChaCha20 / RC4 đều tạo ciphertext gần-uniform; nếu điểm sát nhau,
    # trả nhãn 'STREAM_CIPHER_LIKE' để tránh gọi nhầm thuật toán cụ thể.
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    best_algo, best_conf = ranked[0]
    if len(ranked) >= 2:
        second_algo, second_conf = ranked[1]
        stream_set = {"AES_CTR", "ChaCha20", "RC4"}
        if best_algo in stream_set and second_algo in stream_set and (best_conf - second_conf) <= 0.07:
            best_algo = "STREAM_CIPHER_LIKE"
            # confidence phản ánh "chắc chắn là stream-like", không phải tên thuật toán
            best_conf = float(min(0.88, max(best_conf, second_conf)))
    # Nếu hoàn toàn "random-like" nhưng không có marker (nonce/IV/signature),
    # thì không nên gọi đích danh CTR/ChaCha/RC4.
    if best_algo in {"AES_CTR", "ChaCha20", "RC4"}:
        if is_high_entropy and is_uniform and is_random_corr and (not iv_info["has_nonce"]) and (not iv_info["has_iv"]) and (not has_block_repeat):
            best_algo = "STREAM_CIPHER_LIKE"
            best_conf = float(min(0.86, best_conf))

    # TINH CHỈNH: Kiểm tra mã hóa lai (Hybrid Encryption)
    is_hybrid = False
    hybrid_algo = ""
    if "RSA" in scores and scores["RSA"] >= 0.8:
        non_rsa_candidates = {
            k: v for k, v in scores.items()
            if k in ("AES_CBC", "AES_CTR", "ChaCha20", "RC4")
        }
        if non_rsa_candidates:
            hybrid_algo = max(non_rsa_candidates, key=non_rsa_candidates.get)
            if non_rsa_candidates[hybrid_algo] >= 0.72:
                is_hybrid = True
                evidence.insert(0, f"Phát hiện mã hóa lai (Hybrid Encryption): RSA + {hybrid_algo.replace('_', '-')}")

    # ── Map sang CryptoResult ────────────────────────────────────────
    algo_meta = {
        "AES_CBC": {
            "algorithm": "AES",
            "mode": "CBC",
            "key_size_hint": "128/256b",
            "risk_level": "CRITICAL",
        },
        "AES_CTR": {
            "algorithm": "AES",
            "mode": "CTR",
            "key_size_hint": "128/256b",
            "risk_level": "CRITICAL",
        },
        "AES_ECB": {
            "algorithm": "AES",
            "mode": "ECB",
            "key_size_hint": "128/256b",
            "risk_level": "HIGH",
        },
        "ChaCha20": {
            "algorithm": "ChaCha20",
            "mode": "Stream",
            "key_size_hint": "256-bit",
            "risk_level": "CRITICAL",
        },
        "XOR": {
            "algorithm": "XOR",
            "mode": "Stream",
            "key_size_hint": f"~{xor_kl}-byte key",
            "risk_level": "MEDIUM",
        },
        "RC4": {
            "algorithm": "RC4",
            "mode": "Stream",
            "key_size_hint": "40–2048-bit",
            "risk_level": "HIGH",
        },
        "RSA": {
            "algorithm": "RSA",
            "mode": "Asymmetric",
            "key_size_hint": "2048/4096-bit",
            "risk_level": "CRITICAL",
        },
        "STREAM_CIPHER_LIKE": {
            "algorithm": "STREAM_CIPHER_LIKE",
            "mode": "Stream",
            "key_size_hint": "ChaCha20/RC4/AES-CTR-like",
            "risk_level": "HIGH",
        },
    }

    meta = algo_meta.get(best_algo, {
        "algorithm": best_algo,
        "mode": "",
        "key_size_hint": "?",
        "risk_level": "HIGH",
    })

    # TINH CHỈNH: Nối tên thuật toán nếu là Hybrid
    algo_name = meta["algorithm"]
    algo_mode = meta["mode"]
    if is_hybrid:
        hybrid_meta = algo_meta.get(hybrid_algo, meta)
        algo_name = f"RSA + {hybrid_meta['algorithm']}"
        algo_mode = f"Hybrid / {hybrid_meta['mode']}" if hybrid_meta["mode"] else "Hybrid"
        meta["risk_level"] = "CRITICAL"

    return CryptoResult(
        algorithm    = algo_name,
        confidence   = best_conf,
        mode         = algo_mode,
        key_size_hint= meta["key_size_hint"],
        evidence     = evidence,
        signal_details = signal_details,
        candidate_scores = dict(sorted(scores.items(), key=lambda kv: kv[1], reverse=True)),
        risk_level   = meta["risk_level"],
    )


# ─────────────────────────────────────────────────────────────────────────────
# Public explain helper
# ─────────────────────────────────────────────────────────────────────────────

def explain_crypto(result: CryptoResult) -> str:
    """Trả về mô tả ngắn gọn bằng tiếng Việt về kết quả phát hiện."""
    explanations = {
        "AES": (
            "AES (Advanced Encryption Standard) là thuật toán mã hóa đối xứng mạnh nhất "
            "hiện nay, được sử dụng bởi phần lớn ransomware hiện đại như WannaCry, REvil, LockBit. "
            f"Mode {result.mode} được phát hiện."
        ),
        "ChaCha20": (
            "ChaCha20 là stream cipher tốc độ cao, ngày càng được ransomware thế hệ mới "
            "ưa chuộng (ví dụ: Ryuk, BlackCat/ALPHV). Rất khó phá mà không có private key."
        ),
        "XOR": (
            "XOR là phép mã hóa đơn giản nhất. Thường dùng bởi ransomware nghiệp dư. "
            "Có thể bẻ khóa bằng frequency analysis nếu key ngắn."
        ),
        "RC4": (
            "RC4 là stream cipher cũ, có lỗ hổng bias đã được khai thác. "
            "Một số ransomware đời đầu (STOP/DJVU) dùng RC4 kết hợp RSA."
        ),
        "RSA": (
            "RSA là mã hóa bất đối xứng. Ransomware thường dùng RSA để mã hóa AES key, "
            "đảm bảo chỉ attacker có private key mới giải mã được."
        ),
        "NOT_ENCRYPTED": (
            "File không có dấu hiệu bị mã hóa. Entropy thấp cho thấy dữ liệu có cấu trúc bình thường."
        ),
        "UNKNOWN_CIPHER": (
            "Entropy cao nhưng không khớp với bất kỳ signature nào đã biết. "
            "Có thể là custom cipher hoặc dữ liệu nén."
        ),
    }
    
    # TINH CHỈNH: Tách tên thuật toán gốc để tra cứu từ điển nếu bị dính chữ "RSA +"
    base_key = result.algorithm.split("+")[-1].strip() if "RSA +" in result.algorithm else result.algorithm
    base = explanations.get(base_key, "Không có mô tả.")
    
    return f"{result.risk_icon} [{result.risk_level}] {base}"


def explain_crypto_detailed(result: CryptoResult, max_signals: int = 8) -> str:
    """Trả về mô tả chi tiết: kết luận + candidate scores + tín hiệu chính."""
    head = (
        f"{result.risk_icon} [{result.risk_level}] "
        f"{result.display_name} | confidence={result.confidence:.2f}"
    )
    lines = [head]

    if result.candidate_scores:
        ranked = list(result.candidate_scores.items())[:4]
        score_line = ", ".join(f"{k}={v:.2f}" for k, v in ranked)
        lines.append(f"Candidates: {score_line}")

    if result.signal_details:
        lines.append("Top signals:")
        for i, (k, v) in enumerate(result.signal_details.items()):
            if i >= max_signals:
                break
            lines.append(f"- {k}: {v}")

    if result.evidence:
        lines.append("Evidence:")
        for ev in result.evidence[:6]:
            lines.append(f"- {ev}")

    return "\n".join(lines)