"""
core/crypto_fusion.py
=====================
Score fusion tầng 1 (heuristic) + tầng 2 (ML/fallback family) +
temporal behavior + aggregate disk-write pressure — kèm abstain.
"""

from __future__ import annotations

import numpy as np

from core.crypto_detector import CryptoResult
from core.crypto_family_model import FAMILY_LABELS, heuristic_family_prior

FUSED_LABEL_VI = {
    "not_encrypted": "Không như ciphertext mạnh",
    "aes_like": "Giống block cipher / đối xứng (AES-family)",
    "stream_like": "Giống stream cipher / ngẫu nhiên mạnh (ChaCha/RC4/CTR-like)",
    "xor_like": "Giống XOR / entropy vừa / có cấu trúc lặp",
}


def heuristic_strength(vec: np.ndarray) -> float:
    """Độ tin cậy tầng heuristic khi không có distribution riêng cho 4 family."""
    return float(min(1.0, max(vec) * 1.08))


def fuse_crypto_layers(
    crypto: CryptoResult,
    ml_proba: np.ndarray,
    *,
    ml_source: str,
    entropy_feats: dict,
    temporal_score: float,
    process_score: float,
    weights: tuple[float, float, float, float] = (0.34, 0.38, 0.16, 0.12),
    abstain_max_prob: float = 0.48,
    abstain_gray_entropy: tuple[float, float] = (6.85, 7.42),
    abstain_gray_max: float = 0.58,
) -> dict:
    """
    Trả dict serialize được (float/bool/str/dict/list).
    """
    w_h, w_m, w_t, w_p = weights
    ml_proba = np.asarray(ml_proba, dtype=np.float64)
    ml_proba /= max(ml_proba.sum(), 1e-12)
    prior = heuristic_family_prior(crypto, entropy_feats)

    # Nếu tầng 1 rất tự tin về AES-like (ví dụ AES/CBC), ưu tiên nhất quán kết luận.
    # ML crypto-family chỉ phân 4 nhóm thống kê và đôi khi sẽ kéo sang stream_like
    # khi ciphertext rất "random-like". Khi heuristic đã có bằng chứng mạnh, giảm w_m.
    cs = crypto.candidate_scores or {}
    aes_score = 0.0
    try:
        aes_score = float(
            max((float(v) for k, v in cs.items() if "AES" in str(k).upper()), default=0.0)
        )
    except Exception:
        aes_score = 0.0

    is_not_enc = "NOT_ENCRYPTED" in (crypto.algorithm or "").upper()
    strong_aes = (not is_not_enc) and crypto.confidence >= 0.92 and aes_score >= 0.85
    w_h_eff, w_m_eff = w_h, w_m
    if strong_aes and ml_source == "sklearn":
        # Dịch trọng số từ ML -> heuristic một chút.
        shift = min(0.22, w_m_eff * 0.55)
        w_m_eff = max(0.0, w_m_eff - shift)
        w_h_eff = w_h_eff + shift
        # Bias prior nhẹ về aes_like khi mode gợi ý block-cipher.
        if (crypto.mode or "").upper() in ("CBC", "ECB"):
            prior = prior.astype(np.float64, copy=True)
            prior[1] += 0.12
            prior[2] = max(0.0, prior[2] - 0.07)
            prior[3] = max(0.0, prior[3] - 0.03)
            prior[0] = max(0.0, prior[0] - 0.02)
            prior /= max(prior.sum(), 1e-12)

    fused = w_h_eff * prior + w_m_eff * ml_proba
    fused /= max(fused.sum(), 1e-12)

    enc_mass = float(fused[1:].sum())
    surge = float(np.clip(w_t * temporal_score + w_p * process_score, 0.0, 1.0))
    boosted = fused.copy()
    boosted[0] *= max(0.15, 1.0 - 0.55 * surge * enc_mass)
    boosted[1:] *= (1.0 + 0.85 * surge * (1.0 - boosted[0]))
    boosted /= max(boosted.sum(), 1e-12)

    best_idx = int(np.argmax(boosted))
    best_p = float(boosted[best_idx])
    best_lbl = FAMILY_LABELS[best_idx]

    h_overall = float(entropy_feats.get("overall_entropy", 0.0))
    lo_ent, hi_ent = abstain_gray_entropy
    gray = lo_ent <= h_overall <= hi_ent

    abstain = False
    reasons: list[str] = []
    if best_p < abstain_max_prob:
        abstain = True
        reasons.append(f"max_prob<{abstain_max_prob:.2f}")
    elif gray and best_p < abstain_gray_max:
        abstain = True
        reasons.append("gray_entropy_zone")

    fused_label = (
        "NEEDS_REVIEW" if abstain else FUSED_LABEL_VI.get(best_lbl, best_lbl)
    )

    return {
        "fused_probs": {FAMILY_LABELS[i]: float(boosted[i]) for i in range(4)},
        "fused_class": best_lbl,
        "fused_display": fused_label,
        "abstain": abstain,
        "abstain_reasons": reasons,
        "ml_source": ml_source,
        "weights": {"heuristic": w_h_eff, "ml": w_m_eff, "temporal": w_t, "process": w_p},
        "inputs": {
            "temporal_score": temporal_score,
            "process_pressure": process_score,
            "heuristic_strength": heuristic_strength(prior),
            "overall_entropy": h_overall,
            "aes_score": float(aes_score),
            "strong_aes_gate": bool(strong_aes),
        },
        "prior_vec": {FAMILY_LABELS[i]: float(prior[i]) for i in range(4)},
        "ml_vec": {FAMILY_LABELS[i]: float(ml_proba[i]) for i in range(4)},
    }
