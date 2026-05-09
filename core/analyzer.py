"""
core/analyzer.py
================
MODULE 6 — Phân tích file thực tế & phát hiện thời gian thực

Hằng số:
  - MAGIC_BYTES_WHITELIST          : 22 định dạng entropy-cao hợp pháp
  - _RANSOM_EXTENSIONS             : extension thường dùng bởi ransomware
  - _COMPRESS_OR_MEDIA_EXTENSIONS  : extension nén/media hợp pháp

Hàm công khai:
  - analyze_real_file(filepath, record_temporal=False) → dict (19 features + crypto/fusion metadata)
  - realtime_detection_demo(model, scan_dir, max_workers)

Hàm nội bộ:
  - _detect_magic_bytes(header)    → str | None
  - _analyze_one_file_worker(path) → worker cho ProcessPoolExecutor
"""

from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from core.entropy import extract_entropy_features, _read_file_safe
from core.dataset import FEATURE_COLUMNS
from core.crypto_detector import detect_crypto_algorithm, CryptoResult
from core.crypto_family_features import extract_crypto_extended_features
from core.crypto_family_model import predict_family_proba_ml
from core.crypto_temporal import get_temporal_tracker
from core.crypto_process_context import get_disk_write_pressure_score
from core.crypto_fusion import fuse_crypto_layers

# ─────────────────────────────────────────────────────────────────────────────
# MAGIC BYTES — 22 định dạng entropy-cao hợp pháp
# ─────────────────────────────────────────────────────────────────────────────

MAGIC_BYTES_WHITELIST: list[tuple[bytes, str]] = [
    (b'\x50\x4B\x03\x04', 'ZIP/DOCX/XLSX/PPTX'),
    (b'\x50\x4B\x05\x06', 'ZIP/empty'),
    (b'\x50\x4B\x07\x08', 'ZIP/spanned'),
    (b'\xFF\xD8\xFF',      'JPEG'),
    (b'\x89\x50\x4E\x47', 'PNG'),
    (b'\x25\x50\x44\x46', 'PDF'),
    (b'\x1F\x8B',          'GZIP'),
    (b'\xFD\x37\x7A\x58', 'XZ'),
    (b'\x42\x5A\x68',      'BZIP2'),
    (b'\x52\x61\x72\x21', 'RAR'),
    (b'\x37\x7A\xBC\xAF', '7-ZIP'),
    (b'\x4D\x5A',          'PE Executable (MZ)'),
    (b'\x7F\x45\x4C\x46', 'ELF Executable'),
    (b'\xFF\xFB',          'MP3'),
    (b'\x49\x44\x33',      'MP3 (ID3)'),
    (b'\x1A\x45\xDF\xA3', 'MKV/WEBM'),
    (b'\x00\x00\x00\x18', 'MP4/MOV'),
    (b'\x00\x00\x00\x20', 'MP4/MOV'),
    (b'\x66\x74\x79\x70', 'MP4 (ftyp)'),
    (b'\x4F\x67\x67\x53', 'OGG'),
    (b'\x52\x49\x46\x46', 'WAV/AVI/RIFF'),
    (b'\x28\xB5\x2F\xFD', 'ZSTD'),
    (b'\x04\x22\x4D\x18', 'LZ4'),
]

# Extension thường gặp của file bị đổi tên bởi ransomware
_RANSOM_EXTENSIONS = {
    '.encrypted', '.enc', '.locked', '.crypto', '.crypt',
    '.wannacry', '.wcry', '.wncry', '.locky', '.cerber',
    '.zepto', '.thor', '.aesir', '.xtbl', '.vault', '.crypz',
    '.onion', '.payransom', '.paybtcs', '.good', '.ecc',
    '.ezz', '.exx', '.xyz', '.zzz', '.aaa', '.abc', '.ccc',
    '.vvv', '.xxx', '.ttt', '.micro', '.fun', '.gruzin',
    '.kkk', '.lol', '.megacode', '.nametall',
}

# Extension nén/media hợp pháp (entropy cao nhưng KHÔNG phải ransomware)
_COMPRESS_OR_MEDIA_EXTENSIONS = {
    # Archive
    '.zip', '.gz', '.bz2', '.xz', '.7z', '.rar', '.tar',
    '.tgz', '.tbz2', '.lz4', '.zst', '.br', '.lzma', '.cab',
    # Office (ZIP bên trong)
    '.docx', '.xlsx', '.pptx', '.odt', '.ods', '.odp',
    # Video
    '.mp4', '.mkv', '.avi', '.mov', '.wmv', '.flv', '.webm',
    # Audio
    '.mp3', '.aac', '.ogg', '.flac', '.m4a', '.wma',
    # Image
    '.jpg', '.jpeg', '.png', '.gif', '.webp', '.heic', '.tiff',
    # Document (stream nén)
    '.pdf',
    # Executable (thường bị pack UPX)
    '.exe', '.dll', '.sys',
    # Database backup
    '.bak',
}


# ─────────────────────────────────────────────────────────────────────────────
# Magic Bytes detection
# ─────────────────────────────────────────────────────────────────────────────

def _detect_magic_bytes(header: bytes) -> str | None:
    """
    Trả về tên format nếu header khớp với magic bytes đã biết, else None.

    Dùng 16 byte đầu tiên để tránh phụ thuộc extension
    (ransomware có thể đổi extension; format thực không thay đổi).

    Args:
        header: Ít nhất 16 byte đầu của file.
    Returns:
        str tên format hoặc None.
    """
    for magic, fmt_name in MAGIC_BYTES_WHITELIST:
        if header[:len(magic)] == magic:
            return fmt_name
    return None


# ─────────────────────────────────────────────────────────────────────────────
# Phân tích file thực tế
# ─────────────────────────────────────────────────────────────────────────────

def analyze_real_file(filepath: str, *, record_temporal: bool = False) -> dict:
    """
    Phân tích một tệp thực tế trên disk và tạo vector 19 đặc trưng.

    Cải tiến v2.0:
      - Dùng mmap thay vì f.read() toàn bộ → an toàn với file GB
      - Magic Bytes detection để giảm false positive
      - has_crypto_api và extension_changed là 2 đặc trưng độc lập
      - Thêm 4 đặc trưng kháng-evasion

    Args:
        filepath: Đường dẫn tuyệt đối tới tệp.
    Returns:
        dict: Vector 19 đặc trưng sẵn sàng đưa vào model.
    Raises:
        FileNotFoundError: Nếu tệp không tồn tại.
        IOError: Nếu không thể đọc tệp.
    """
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy tệp: {filepath}")

    data = _read_file_safe(path)
    if data is None:
        raise IOError(f"Không thể đọc tệp (permission denied?): {filepath}")

    # ── Tính các đặc trưng entropy ────────────────────────────────────
    entropy_feats = extract_entropy_features(data)

    ext       = path.suffix.lower()
    header_16 = data[:16] if len(data) >= 16 else data

    # ── Magic Bytes detection ─────────────────────────────────────────
    detected_format   = _detect_magic_bytes(header_16)
    is_known_compressed = (
        detected_format is not None or
        ext in _COMPRESS_OR_MEDIA_EXTENSIONS
    )

    # ── Suy luận đặc trưng hành vi ───────────────────────────────────
    # has_crypto_api: heuristic dựa trên extension ransomware đã biết
    has_crypto_api    = 1 if ext in _RANSOM_EXTENSIONS else 0
    # extension_changed: tách biệt để 2 features có thể phân kỳ khi có data thực
    extension_changed = 1 if ext in _RANSOM_EXTENSIONS else 0

    # write_read_ratio: ước lượng không vòng tròn
    if is_known_compressed:
        write_read_ratio = 0.10          # file nén hợp pháp: ghi 1 lần
    elif ext in _RANSOM_EXTENSIONS:
        write_read_ratio = 0.95          # extension ransomware đã biết
    else:
        null_r  = entropy_feats['null_block_ratio']
        spread  = min(entropy_feats['entropy_spread'] / 5.0, 1.0)
        h_ratio = entropy_feats['high_entropy_ratio']
        raw = 0.15 + 0.65 * h_ratio * (1 - spread) - 0.20 * null_r
        write_read_ratio = float(np.clip(raw, 0.0, 1.0))

    is_compressed_format = int(is_known_compressed)

    # ── Crypto algorithm detection ────────────────────────────────────
    try:
        _tmp_feats = {
            'overall_entropy':      entropy_feats['overall_entropy'],
            'high_entropy_ratio':   entropy_feats['high_entropy_ratio'],
            'chi_square_score':     entropy_feats['chi_square_score'],
            'byte_autocorrelation': entropy_feats['byte_autocorrelation'],
            'monte_carlo_pi_err':   entropy_feats['monte_carlo_pi_err'],
            'header_body_contrast': entropy_feats['header_body_contrast'],
        }
        crypto_result: CryptoResult = detect_crypto_algorithm(data, _tmp_feats)
    except Exception:
        crypto_result = CryptoResult(
            algorithm="UNKNOWN", confidence=0.0,
            risk_level="UNKNOWN", evidence=[]
        )

    fusion_out: dict = {}
    crypto_ext_feats: dict = {}
    ml_src = "none"
    try:
        crypto_ext_feats = extract_crypto_extended_features(data)
        ml_vec, ml_src = predict_family_proba_ml(
            entropy_feats,
            crypto_ext_feats,
            crypto_result,
            is_compressed_format=is_compressed_format,
        )

        if record_temporal:
            tracker = get_temporal_tracker()
            tracker.record_scan(float(entropy_feats["overall_entropy"]), filepath)
            temporal_score, temporal_detail = tracker.behavior_score()
        else:
            temporal_score, temporal_detail = 0.0, {
                "mode": "no_temporal_window",
                "hint": "Bật record_temporal từ GUI để có burst-score.",
            }

        proc_score, proc_note = get_disk_write_pressure_score()

        fusion_out = fuse_crypto_layers(
            crypto_result,
            ml_vec,
            ml_source=ml_src,
            entropy_feats=entropy_feats,
            temporal_score=temporal_score,
            process_score=proc_score,
        )
        fusion_out["inputs"]["temporal_detail"] = temporal_detail
        fusion_out["inputs"]["process_note"] = proc_note
    except Exception:
        fusion_out = {
            "fused_probs": {k: 0.25 for k in ["not_encrypted", "aes_like", "stream_like", "xor_like"]},
            "fused_class": "stream_like",
            "fused_display": "NEEDS_REVIEW",
            "abstain": True,
            "abstain_reasons": ["fusion_error"],
            "ml_source": "error",
            "weights": {"heuristic": 0.34, "ml": 0.38, "temporal": 0.16, "process": 0.12},
            "inputs": {
                "temporal_score": 0.0,
                "process_pressure": 0.5,
                "heuristic_strength": 0.0,
                "overall_entropy": float(entropy_feats.get("overall_entropy", 0.0)),
            },
            "prior_vec": {},
            "ml_vec": {},
        }
        crypto_ext_feats = {}

    return {
        'entropy_mean':          entropy_feats['entropy_mean'],
        'entropy_std':           entropy_feats['entropy_std'],
        'entropy_max':           entropy_feats['entropy_max'],
        'entropy_min':           entropy_feats['entropy_min'],
        'header_entropy':        entropy_feats['header_entropy'],
        'overall_entropy':       entropy_feats['overall_entropy'],
        'file_size':             entropy_feats['file_size'],
        'has_crypto_api':        has_crypto_api,
        'write_read_ratio':      write_read_ratio,
        'extension_changed':     extension_changed,
        'high_entropy_ratio':    entropy_feats['high_entropy_ratio'],
        'null_block_ratio':      entropy_feats['null_block_ratio'],
        'bimodal_score':         entropy_feats['bimodal_score'],
        'entropy_spread':        entropy_feats['entropy_spread'],
        'is_compressed_format':  is_compressed_format,
        # v3.0 — 4 đặc trưng thống kê nâng cao
        'chi_square_score':      entropy_feats['chi_square_score'],
        'byte_autocorrelation':  entropy_feats['byte_autocorrelation'],
        'monte_carlo_pi_err':    entropy_feats['monte_carlo_pi_err'],
        'header_body_contrast':  entropy_feats['header_body_contrast'],
        # Metadata display (không dùng trong model)
        '_magic_format':         detected_format or 'unknown',
        '_is_known_compressed':  is_known_compressed,
        # v4.0 — Crypto algorithm detection
        '_crypto_algorithm':     crypto_result.algorithm,
        '_crypto_mode':          crypto_result.mode,
        '_crypto_key_hint':      crypto_result.key_size_hint,
        '_crypto_confidence':    crypto_result.confidence,
        '_crypto_risk':          crypto_result.risk_level,
        '_crypto_display':       crypto_result.display_name,
        '_crypto_evidence':      crypto_result.evidence,
        '_crypto_signal_details':     dict(crypto_result.signal_details),
        '_crypto_candidate_scores':   dict(crypto_result.candidate_scores),
        # v5 multi-layer fusion + crypto-family ML (optional .pkl)
        '_crypto_ext_features':       dict(crypto_ext_feats),
        '_crypto_family_probs':       dict(fusion_out.get("fused_probs", {})),
        '_crypto_ml_source':          ml_src,
        '_crypto_abstain':            bool(fusion_out.get("abstain", True)),
        '_crypto_fused_display':      fusion_out.get("fused_display", "NEEDS_REVIEW"),
        '_crypto_fusion':             fusion_out,
    }



# ─────────────────────────────────────────────────────────────────────────────
# Worker cho ProcessPoolExecutor
# ─────────────────────────────────────────────────────────────────────────────

def _analyze_one_file_worker(filepath_str: str) -> tuple:
    """
    Worker function chạy trong subprocess (ProcessPoolExecutor).
    Phải là top-level function để có thể pickle.

    Returns:
        (filepath_str, feature_dict_or_None, error_message_or_None)
    """
    try:
        feats = analyze_real_file(filepath_str)
        return (filepath_str, feats, None)
    except Exception as e:
        return (filepath_str, None, str(e))


# ─────────────────────────────────────────────────────────────────────────────
# Phát hiện thời gian thực (CLI demo)
# ─────────────────────────────────────────────────────────────────────────────

def realtime_detection_demo(model,
                            scan_dir: str | None = None,
                            max_workers: int = 4):
    """
    Phát hiện ransomware thời gian thực trên thư mục.

    Quét song song bằng ProcessPoolExecutor (vượt GIL):
      - Mỗi file chạy trong subprocess riêng
      - max_workers=4 để không chiếm quá nhiều CPU

    Args:
        model      : Model đã huấn luyện.
        scan_dir   : Thư mục cần quét (None = quét 3 file test mặc định).
        max_workers: Số process song song tối đa.
    """
    import sys
    print("\n" + "=" * 62)
    print("     PHÁT HIỆN THỜI GIAN THỰC — PHÂN TÍCH FILE THỰC TẾ v2.0")
    print("=" * 62)

    script_dir = Path(sys.argv[0]).parent
    base_dir   = Path(scan_dir) if scan_dir else script_dir

    default_targets = [
        base_dir / 'test_uniform.txt',
        base_dir / 'test_normal.txt',
        base_dir / 'test_ransomware.enc',
    ]

    if scan_dir:
        targets = sorted(
            p for p in base_dir.iterdir()
            if p.is_file() and not p.name.startswith('.')
        )
    else:
        targets = [p for p in default_targets if p.exists()]

    if not targets:
        print("  [WARN] Không tìm thấy tệp nào để phân tích.")
        return

    print(f"\n  Thư mục quét    : {base_dir}")
    print(f"  Số tệp phân tích: {len(targets)}")
    print(f"  Parallel workers: {min(max_workers, len(targets))}\n")

    ransom_count  = 0
    results_order = {str(p): None for p in targets}

    with ProcessPoolExecutor(max_workers=min(max_workers, len(targets))) as pool:
        future_map = {
            pool.submit(_analyze_one_file_worker, str(fp)): fp
            for fp in targets
        }
        for future in as_completed(future_map):
            filepath_str, feats, err = future.result()
            results_order[filepath_str] = (feats, err)

    for fp in targets:
        entry = results_order.get(str(fp))
        if entry is None:
            continue
        feats, err = entry

        if err or feats is None:
            print(f"  [SKIP] {fp.name}: {err}")
            continue

        row    = [feats[col] for col in FEATURE_COLUMNS]
        X_samp = np.array([row])
        pred   = model.predict(X_samp)[0]
        prob   = model.predict_proba(X_samp)[0][1]
        label  = 'RANSOMWARE' if pred == 1 else 'SẠCH'
        icon   = '⚠️ ' if pred == 1 else '✅'

        if pred == 1:
            ransom_count += 1

        magic_info      = feats.get('_magic_format', 'unknown')
        compressed_flag = ("- đã biết là file nén/media (FP giảm)"
                           if feats.get('_is_known_compressed') else "")

        print(f"  {'─'*58}")
        print(f"  Tệp             : {fp.name}")
        print(f"  Kích thước      : {feats['file_size']:,} bytes")
        print(f"  Magic Format    : {magic_info} {compressed_flag}")
        print(f"  Entropy TB      : {feats['entropy_mean']:.4f}")
        print(f"  Entropy tổng    : {feats['overall_entropy']:.4f}")
        print(f"  Header entropy  : {feats['header_entropy']:.4f}")
        print(f"  Block cao (>7.0): {feats['high_entropy_ratio']:.2%} blocks")
        print(f"  Null blocks     : {feats['null_block_ratio']:.2%} blocks")
        print(f"  Bimodal score   : {feats['bimodal_score']:.4f}")
        print(f"  Kết quả         : {icon} {label}  (xác suất: {prob:.2%})")

    print(f"  {'─'*58}")
    print(f"\n  Tổng kết: {ransom_count}/{len(targets)} tệp bị phát hiện là RANSOMWARE")
    if ransom_count > 0:
        print("  [CẢNH BÁO] Phát hiện dấu hiệu ransomware trong hệ thống! ⚠️")
    else:
        print("  [AN TOÀN] Không phát hiện ransomware trong các tệp đã quét. ✅")
