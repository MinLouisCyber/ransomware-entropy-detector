"""
core/crypto_process_context.py
================================
Gợi ý “process / I/O pressure” (yếu, heuristic) — không gắn file ↔ PID (cần driver).
Dùng psutil nếu có: tổng write bytes delta trên cửa sổ ngắn.
"""

from __future__ import annotations

import threading
import time

_prev_total_write: int | None = None
_prev_t: float = 0.0
_lock = threading.Lock()


def get_disk_write_pressure_score() -> tuple[float, str]:
    """
    Trả về score 0..1 (cao = nhiều ghi đĩa gần đây) và ghi chú ngắn.
    Không có psutil / lỗi → 0.5 neutral.
    """
    global _prev_total_write, _prev_t
    try:
        import psutil
    except ImportError:
        return 0.5, "psutil không có — neutral"

    now = time.time()
    total_w = 0
    try:
        for p in psutil.process_iter(["pid", "io_counters"]):
            try:
                io = p.info.get("io_counters")
                if io is None:
                    continue
                total_w += int(io.write_bytes)
            except (psutil.Error, PermissionError):
                continue
    except Exception:
        return 0.5, "psutil I/O read error — neutral"

    with _lock:
        dt = now - _prev_t
        if _prev_total_write is None or dt < 0.4:
            _prev_total_write = total_w
            _prev_t = now
            return 0.5, "calibrating I/O baseline"

        delta = max(total_w - _prev_total_write, 0)
        _prev_total_write = total_w
        _prev_t = now

    # Chuẩn hóa đại khái: ≥ 40 MB trong ~0.5s → saturation
    mb_s = delta / max(dt, 1e-3) / (1024 * 1024)
    score = min(1.0, mb_s / 80.0)
    note = f"≈ {mb_s:.1f} MB/s write aggregate (weak signal)"
    return float(score), note
