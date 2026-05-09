"""
core/crypto_temporal.py
=======================
Tầng temporal: burst nhiều file entropy cao / đổi tên trong cửa sổ thời gian.
Thread-safe singleton cho worker GUI.
"""

from __future__ import annotations

import threading
import time
from collections import deque

_tracker_lock = threading.Lock()
_tracker_singleton: TemporalBurstTracker | None = None


def get_temporal_tracker() -> TemporalBurstTracker:
    global _tracker_singleton
    with _tracker_lock:
        if _tracker_singleton is None:
            _tracker_singleton = TemporalBurstTracker()
        return _tracker_singleton


class TemporalBurstTracker:
    """
    Theo dõi các sự kiện scan trong cửa sổ cố định.
    Rename được cộng thêm weighted count (spam đổi tên ransomware).
    """

    def __init__(self, window_sec: float = 50.0, max_rename_weight: float = 3.0):
        self._window_sec = window_sec
        self._events: deque[tuple[float, float, str]] = deque()  # (ts, entropy, kind)
        self._rename_weight = max_rename_weight
        self._lock = threading.Lock()

    def _prune(self, now: float) -> None:
        cutoff = now - self._window_sec
        while self._events and self._events[0][0] < cutoff:
            self._events.popleft()

    def record_scan(self, entropy: float, path: str = "") -> None:
        now = time.time()
        with self._lock:
            self._prune(now)
            self._events.append((now, float(entropy), path))

    def record_rename(self) -> None:
        now = time.time()
        with self._lock:
            self._prune(now)
            # entropy giả lập trung bình cao (đổi tên thường đi kèm ghi file)
            self._events.append((now, 7.6, "__rename__"))

    def behavior_score(self) -> tuple[float, dict[str, float]]:
        """
        Trả về điểm 0..1 và thống kê giải thích.
        """
        now = time.time()
        with self._lock:
            self._prune(now)
            n = len(self._events)
            if n == 0:
                return 0.0, {"events": 0.0, "high_h_frac": 0.0, "rename_equiv": 0.0, "rate_per_min": 0.0}

            high = sum(1 for _, h, p in self._events if h >= 7.45 and p != "__rename__")
            renames = sum(1 for _, _, p in self._events if p == "__rename__")
            eff = n + renames * (self._rename_weight - 1.0)
            span = min(self._window_sec, max(now - self._events[0][0], 1e-3))
            rate_per_min = eff / span * 60.0
            high_frac = high / max(n, 1)

            # Chuẩn hóa: ~12 sự kiện hiệu dụng / phút → gần bão hòa
            rate_norm = max(0.0, min(1.0, rate_per_min / 12.0))
            raw = 0.35 * rate_norm + 0.45 * high_frac + 0.25 * min(renames / 5.0, 1.0)
            score = max(0.0, min(1.0, raw))
            detail = {
                "events": float(n),
                "high_h_frac": float(high_frac),
                "rename_equiv": float(renames),
                "rate_per_min": float(rate_per_min),
            }
            return score, detail
