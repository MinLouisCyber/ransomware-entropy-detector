#!/usr/bin/env python3
"""
Sinh dataset tổng hợp phong phú + huấn luyện tầng 2 HistGradientBoosting 4 lớp (crypto family).
Lưu: crypto_family_model.pkl (cạnh README).

Chạy từ thư mục gốc repo:
    python train_crypto_family_model.py
"""

from __future__ import annotations

import sys
import time
import zlib
from pathlib import Path
import os

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_sample_weight

try:
    import joblib
except ImportError:
    joblib = None

from core.entropy import extract_entropy_features
from core.crypto_family_features import extract_crypto_extended_features
from core.crypto_family_model import FEATURE_ORDER, FAMILY_LABELS, build_family_feature_matrix

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "crypto_family_model.pkl"

N_SAMPLES = int(os.getenv("CF_SAMPLES", "6000"))
RNG = np.random.default_rng(42)


def _bytes_texty() -> bytes:
    words = [
        b"the quick brown fox jumps over ",
        b"lazy dog. lazy dog. lazy dog. ",
        b"lorem ipsum dolor sit amet ",
        b"ransom research lab ptit entropy ",
        b"a" * 40 + b"\n",
        (
            b"Vietnamese sample: \xc4\x91\xc3\xa2y l\xc3\xa0 "
            b"v\xc4\x83n b\xe1\xba\xa3n m\xe1\xba\xabu "
        ),
    ]
    chunks: list[bytes] = []
    for _ in range(int(RNG.integers(80, 300))):
        chunks.append(bytes([int(RNG.integers(32, 127))]) + bytes(RNG.choice(words)))
    return b"".join(chunks)


def _guess_compressed_magic(b: bytes) -> float:
    if b.startswith((b"%PDF", b"\x1f\x8b", b"PK\x03\x04")):
        return 1.0
    return 0.0


def _low_entropy_stub() -> bytes:
    kind = int(RNG.integers(0, 3))
    if kind == 0:
        return b"MZ" + bytes(RNG.integers(48, 90, size=510, dtype=np.uint8))
    if kind == 1:
        return b"%PDF-1.4\n" + b"x" * int(RNG.integers(180, 1200))
    return bytes(RNG.integers(97, 123, size=int(RNG.integers(200, 800)), dtype=np.uint8))


def synth_sample(cls: int) -> bytes:
    """Sinh payload thống kê khớp từng lớp một phần; trộn biến thể để giảm overfit synth."""
    if cls == 0:
        kind = int(RNG.integers(0, 7))
        if kind == 0:
            return _bytes_texty()[: int(RNG.integers(2000, 12000))]
        if kind == 1:
            raw = RNG.integers(0, 256, size=int(RNG.integers(900, 5200)), dtype=np.uint8)
            return zlib.compress(raw.tobytes(), level=int(RNG.integers(3, 9)))
        if kind == 2:
            return zlib.compress(
                _bytes_texty()[: int(RNG.integers(700, 8000))],
                level=int(RNG.integers(3, 9)),
            )
        if kind == 3:
            return _low_entropy_stub() + _bytes_texty()[: int(RNG.integers(400, 3500))]
        if kind == 4:
            t = _bytes_texty()[int(RNG.integers(800, 3000)):][: int(RNG.integers(1000, 6000))]
            return zlib.compress(t, level=int(RNG.integers(6, 9))) + t[:120]
        if kind == 5:
            h = _low_entropy_stub()
            rnd = RNG.integers(0, 256, size=int(RNG.integers(900, 4000)), dtype=np.uint8)
            return h + rnd.tobytes()
        head = bytes(RNG.choice([b"%PDF-1.4\n", b"PK\x03\x04"])) + RNG.integers(32, 120, size=96).astype(
            np.uint8
        ).tobytes()
        return head + RNG.integers(0, 256, size=int(RNG.integers(1500, 7000)), dtype=np.uint8).tobytes()

    if cls == 3:
        base = _bytes_texty()[: int(RNG.integers(2400, 13000))]
        kl = int(RNG.choice([1, 2, 3, 4, 7, 11, 13, 31, 64]))
        key = bytes(RNG.integers(1, 256, size=max(1, kl), dtype=np.uint8))
        xor_body = bytes(b ^ key[i % len(key)] for i, b in enumerate(base))

        variant = int(RNG.integers(0, 4))
        if variant == 0:
            return xor_body
        if variant == 1:
            half = len(xor_body) // 2
            return xor_body[:half] + base[half:]
        if variant == 2:
            k2 = RNG.integers(0, 256, size=min(96, len(xor_body)), dtype=np.uint8)
            spiced = xor_body[:320] + bytes(
                xor_body[320 + i] ^ int(k2[i % len(k2)])
                for i in range(min(len(xor_body) - 320, 4096))
            )
            return spiced
        return key * 8 + xor_body[int(RNG.integers(0, 40)):]

    if cls == 1:
        iv = RNG.integers(0, 256, size=16, dtype=np.uint8).tobytes()
        nb = int(RNG.integers(96, 720))
        body = RNG.integers(0, 256, size=nb * 16, dtype=np.uint8).tobytes()
        out = iv + body
        if RNG.random() < 0.42:
            out = _low_entropy_stub()[: int(RNG.integers(96, 1200))] + out
        if RNG.random() < 0.28:
            pad_n = int(RNG.integers(1, 17))
            out += bytes([pad_n]) * pad_n
        rem = (-len(out)) % 16
        if rem:
            out += RNG.integers(0, 256, size=rem, dtype=np.uint8).tobytes()
        return out

    # cls == 2 · uniform nhiễu, prefix ngắn và độ dài thường không bội 16
    pre = RNG.integers(0, 256, size=int(RNG.integers(7, 55)), dtype=np.uint8).tobytes()
    n = int(RNG.integers(2200, 15000))
    if RNG.random() < 0.9:
        bump = int(RNG.integers(1, 16))
        n = ((n // 16) * 16) + bump

    keystream_like = RNG.integers(0, 256, size=n, dtype=np.uint8).tobytes()
    blob = pre + keystream_like
    if len(blob) % 16 == 0 and RNG.random() < 0.85:
        blob += bytes([int(RNG.integers(1, 256))])
    return blob


def row_for_bytes(b: bytes, label: int) -> tuple[list[float], int]:
    ef = extract_entropy_features(b)
    xf = extract_crypto_extended_features(b)
    is_cf = _guess_compressed_magic(b)
    xm = build_family_feature_matrix(
        ef, xf, is_compressed_format=is_cf,
    )[0]
    return xm.tolist(), label


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass
    print(f"Sinh {N_SAMPLES} mẫu + trích {len(FEATURE_ORDER)} đặc trưng…")
    xs: list[list[float]] = []
    y: list[int] = []

    each = max(N_SAMPLES // 4, 1)
    t0 = time.perf_counter()
    for cls in range(4):
        for i in range(each):
            b = synth_sample(cls)
            row, lbl = row_for_bytes(b, cls)
            xs.append(row)
            y.append(lbl)
            if (i + 1) % 500 == 0:
                dt = time.perf_counter() - t0
                done = cls * each + (i + 1)
                rate = done / max(dt, 1e-9)
                print(f"  - done {done}/{each*4} samples ({rate:.1f}/s)")

    X = np.asarray(xs, dtype=np.float64)
    Y = np.asarray(y, dtype=np.int32)
    Xtr, Xte, ytr, yte = train_test_split(
        X, Y, test_size=0.22, random_state=42, stratify=Y,
    )

    clf = HistGradientBoostingClassifier(
        learning_rate=0.07,
        max_iter=380,
        max_depth=14,
        min_samples_leaf=8,
        l2_regularization=0.12,
        max_leaf_nodes=127,
        random_state=42,
    )
    sw_tr = compute_sample_weight("balanced", ytr)
    clf.fit(Xtr, ytr, sample_weight=sw_tr)

    y_pred = clf.predict(Xte)
    acc = float((y_pred == yte).mean())
    macro_f1 = classification_report(yte, y_pred, digits=4, zero_division=0, output_dict=True)[
        "macro avg"]["f1-score"]

    print(f"Hold-out accuracy (synth): {acc:.4f}")
    print(f"Macro F1 (synth):          {macro_f1:.4f}")
    print("Confusion matrix [rows=true, cols=pred]:")
    cm = confusion_matrix(yte, y_pred, labels=[0, 1, 2, 3])
    print(cm)
    print(classification_report(
        yte, y_pred, target_names=list(FAMILY_LABELS), digits=4, zero_division=0,
    ))

    if joblib is None:
        raise SystemExit("Cần cài dependency: pip install joblib")

    joblib.dump(
        {
            "model": clf,
            "feature_order": FEATURE_ORDER,
            "classes": list(FAMILY_LABELS),
            "trained_on_samples": len(Y),
            "accuracy_synth_holdout": acc,
            "macro_f1_synth": float(macro_f1),
            "classifier": "HistGradientBoostingClassifier",
            "feature_count": len(FEATURE_ORDER),
        },
        OUT,
    )
    print(f"Đã lưu -> {OUT}")


if __name__ == "__main__":
    main()
