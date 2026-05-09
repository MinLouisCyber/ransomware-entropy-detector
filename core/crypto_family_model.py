"""
core/crypto_family_model.py
===========================
Tầng 2 — phân loại “crypto family” (multiclass probabilities).
Optional: joblib model `crypto_family_model.pkl` sinh bởi `train_crypto_family_model.py`.
Fallback: softmax từ heuristic (candidate_scores) + entropy/feature snapshot.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from core.crypto_detector import CryptoResult

FAMILY_LABELS = ("not_encrypted", "aes_like", "stream_like", "xor_like")

FEATURE_ORDER = [
    "overall_entropy",
    "high_entropy_ratio",
    "file_size",
    "len_mod16",
    "len_is_multiple_16",
    "entropy_mean",
    "entropy_std",
    "chi_square_score",
    "byte_autocorrelation",
    "monte_carlo_pi_err",
    "header_body_contrast",
    "null_block_ratio",
    "entropy_spread",
    "bimodal_score",
    "bigram_concentration",
    "fft_high_band_ratio",
    "high_entropy_run_max",
    "high_entropy_run_mean",
    "autocorr_peak",
    "entropy_block_peak_gap",
    "byte_mass_top10",
    "is_compressed_format",
]

_MODEL_CACHE: dict[str, Any] = {}


def _model_path() -> Path:
    return Path(__file__).resolve().parents[1] / "crypto_family_model.pkl"


def _load_bundle() -> dict[str, Any] | None:
    if "bundle" in _MODEL_CACHE:
        return _MODEL_CACHE["bundle"]
    p = _model_path()
    if not p.is_file():
        _MODEL_CACHE["bundle"] = None
        return None
    try:
        import joblib

        bundle = joblib.load(p)
        _MODEL_CACHE["bundle"] = bundle
        return bundle
    except Exception:
        _MODEL_CACHE["bundle"] = None
        return None


def build_family_feature_matrix(
    entropy_feats: dict, ext_feats: dict, *, is_compressed_format: int | float
) -> np.ndarray:
    row: list[float] = []
    for k in FEATURE_ORDER:
        if k in ext_feats:
            row.append(float(ext_feats[k]))
        elif k == "is_compressed_format":
            row.append(float(is_compressed_format))
        else:
            row.append(float(entropy_feats.get(k, 0.0)))
    return np.asarray([row], dtype=np.float64)


def heuristic_family_prior(crypto: CryptoResult, entropy_feats: dict) -> np.ndarray:
    """Phân phối 4-lớp từ tầng 1 khi không có model."""
    p = np.zeros(4, dtype=np.float64)
    algo = (crypto.algorithm or "").upper()

    if "NOT_ENCRYPTED" in algo:
        p[0] = 0.94
        p[1:] = (1.0 - p[0]) / 3.0
        p /= p.sum()
        return p

    sc = crypto.candidate_scores or {}
    for raw_k, v in sc.items():
        k = raw_k.upper()
        try:
            w = float(v)
        except (TypeError, ValueError):
            continue
        if k == "XOR":
            p[3] += w * 1.2
        elif k in ("RC4", "CHACHA20") or "STREAM" in k:
            p[2] += w
        elif "AES" in k or k.startswith("RSA"):
            p[1] += w * (0.95 if "AES" in k else 0.55)
            p[2] += w * (0.05 if "AES" in k else 0.45)

    h = float(entropy_feats.get("overall_entropy", 0.0))
    if h < 6.55 and float(entropy_feats.get("high_entropy_ratio", 1.0)) < 0.22:
        p[0] += 0.45

    if p.sum() < 1e-9:
        if h >= 7.55:
            p[2] = 0.55
            p[1] = 0.35
            p[3] = 0.08
            p[0] = 0.02
        else:
            p[0] = 0.7
            p[1] = 0.1
            p[2] = 0.1
            p[3] = 0.1

    p /= p.sum()

    chi = float(entropy_feats.get("chi_square_score", 0.0))
    if entropy_feats.get("bimodal_score", 0.0) > 2.5 and float(entropy_feats.get("high_entropy_ratio", 0.0)) < 0.6:
        p[3] += 0.18
        p /= p.sum()
    elif chi < 8e-3 and h > 7.65:
        p[2] += 0.1
        p[1] += 0.07
        p /= p.sum()

    return p


def predict_family_proba_ml(
    entropy_feats: dict, ext_feats: dict, crypto: CryptoResult, *, is_compressed_format: int
) -> tuple[np.ndarray, str]:
    """
    Trả về vector xác suất (4,) và nhãn nguồn 'sklearn' | 'fallback'.
    """
    X = build_family_feature_matrix(entropy_feats, ext_feats,
                                    is_compressed_format=is_compressed_format)
    bundle = _load_bundle()
    if bundle is not None:
        clf = bundle.get("model")
        order = bundle.get("feature_order", FEATURE_ORDER)
        if clf is not None and list(order) == list(FEATURE_ORDER):
            try:
                raw = clf.predict_proba(X)[0].astype(np.float64)
                classes = getattr(clf, "classes_", np.arange(len(raw), dtype=int))
                aligned = np.zeros(4, dtype=np.float64)
                for i, cid in enumerate(classes):
                    j = int(cid)
                    if 0 <= j < 4 and i < len(raw):
                        aligned[j] = raw[i]
                if aligned.sum() < 1e-12:
                    raise ValueError("empty proba alignment")
                aligned /= aligned.sum()
                return aligned, "sklearn"
            except Exception:
                pass

    prob = heuristic_family_prior(crypto, entropy_feats)
    return prob, "fallback"


def proba_vector_to_dict(vec: np.ndarray) -> dict[str, float]:
    return {lbl: float(vec[i]) for i, lbl in enumerate(FAMILY_LABELS)}
