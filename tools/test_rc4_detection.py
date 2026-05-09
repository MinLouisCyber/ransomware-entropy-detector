from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.analyzer import analyze_real_file  # noqa: E402


def rc4_crypt(key: bytes, data: bytes) -> bytes:
    # RC4 KSA
    s = list(range(256))
    j = 0
    for i in range(256):
        j = (j + s[i] + key[i % len(key)]) & 0xFF
        s[i], s[j] = s[j], s[i]
    # PRGA
    i = 0
    j = 0
    out = bytearray(len(data))
    for n, b in enumerate(data):
        i = (i + 1) & 0xFF
        j = (j + s[i]) & 0xFF
        s[i], s[j] = s[j], s[i]
        k = s[(s[i] + s[j]) & 0xFF]
        out[n] = b ^ k
    return bytes(out)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    out_dir = ROOT / "data" / "crypto_samples"
    out_dir.mkdir(parents=True, exist_ok=True)

    key = b"ptit-rc4-key"
    plaintext = (
        b"PTIT ransomware entropy research\n"
        b"RC4 test sample. This should look like stream cipher ciphertext.\n"
        # cố tình không bội 16 để tránh bias sang block-cipher modes
        + (b"0123456789abcdef" * 4096)
        + b"zzz"
    )
    ct = rc4_crypt(key, plaintext)

    fp = out_dir / "test_rc4.enc"
    fp.write_bytes(ct)

    feats = analyze_real_file(str(fp))
    print(f"file: {fp}")
    print(f"entropy_overall: {feats['overall_entropy']:.4f}")
    print(f"tang1_display: {feats['_crypto_display']} (conf={feats['_crypto_confidence']:.2f})")
    print(f"tang1_candidates: {feats['_crypto_candidate_scores']}")
    fu = feats.get("_crypto_fusion") or {}
    print(f"ml_source: {fu.get('ml_source')}")
    print(f"fusion_class: {fu.get('fused_class')}  display: {fu.get('fused_display')}")
    print(f"fusion_probs: {fu.get('fused_probs')}")


if __name__ == "__main__":
    main()

