"""
gui/workers.py
==============
Các worker chạy nền (background threads/processes) cho GUI.

Classes / Functions:
  - _scan_worker(paths, model, result_q, stop_evt)
      Worker thread: phân tích từng file, đẩy kết quả vào queue.

  - RealtimeRansomwareHandler(FileSystemEventHandler)  [chỉ tồn tại nếu watchdog OK]
      Watchdog handler: lắng nghe sự kiện tạo/sửa file trong thư mục,
      phân tích real-time và đẩy kết quả vào queue.
"""

import threading
import queue
import time
from pathlib import Path

import numpy as np

from core.analyzer import analyze_real_file
from core.dataset import FEATURE_COLUMNS
from core.crypto_temporal import get_temporal_tracker

# ── Import Watchdog (tùy chọn) ───────────────────────────────────────────────
try:
    from watchdog.observers import Observer
    from watchdog.events import FileSystemEventHandler
    _WATCHDOG_OK = True
except ImportError:
    _WATCHDOG_OK = False
    Observer = None
    FileSystemEventHandler = object   # placeholder để class kế thừa không lỗi


# ─────────────────────────────────────────────────────────────────────────────
# Batch scan worker
# ─────────────────────────────────────────────────────────────────────────────

def _scan_worker(paths: list[Path], model, result_q: queue.Queue,
                 stop_evt: threading.Event):
    """
    Worker thread: phân tích từng file và đẩy kết quả vào queue.
    GUI thread lấy kết quả từ queue để cập nhật bảng.

    Protocol queue:
      ("ROW",  row_dict, done_count, total_count)
      ("ERR",  filename, error_str, done_count, total_count)
      ("DONE", total_count)
      ("STOPPED", done_count, total_count)
    """
    for i, fp in enumerate(paths):
        if stop_evt.is_set():
            result_q.put(("STOPPED", i, len(paths)))
            return
        try:
            feats  = analyze_real_file(str(fp), record_temporal=True)
            row    = [feats[col] for col in FEATURE_COLUMNS]
            X      = np.array([row])
            pred   = model.predict(X)[0]
            prob   = model.predict_proba(X)[0][1]
            status = "RANSOMWARE" if pred == 1 else "SAFE"
            

            crypto_display = feats.get("_crypto_display", "?")
            crypto_algo = feats.get("_crypto_algorithm", "UNKNOWN")
            crypto_conf = feats.get("_crypto_confidence", 0.0)
            crypto_risk = feats.get("_crypto_risk", "UNKNOWN")
            crypto_evidence = feats.get("_crypto_evidence", [])
            crypto_signals = dict(feats.get("_crypto_signal_details") or {})
            crypto_candidates = dict(feats.get("_crypto_candidate_scores") or {})
            crypto_fused = feats.get("_crypto_fused_display", "?")
            crypto_abstain = feats.get("_crypto_abstain", False)
            crypto_family_probs = dict(feats.get("_crypto_family_probs") or {})
            crypto_ml_src = feats.get("_crypto_ml_source", "?")
            crypto_fusion = dict(feats.get("_crypto_fusion") or {})
            
            # Nếu AI phán là SAFE, ghi đè toàn bộ kết quả của Crypto Detector
            if status == "SAFE":
                crypto_display = "NOT_ENCRYPTED"
                crypto_algo = "NOT_ENCRYPTED"
                crypto_risk = "LOW"
                crypto_evidence = ["Mô hình AI đánh giá file an toàn (SAFE). Bỏ qua nhận diện thuật toán mã hóa."]
                crypto_signals.clear()
                crypto_candidates.clear()
                crypto_fused = "Không áp dụng (AI đánh giá SAFE)"
                crypto_abstain = False
                crypto_family_probs.clear()
                crypto_ml_src = "—"
                crypto_fusion.clear()
            # ============================================

            result_q.put(("ROW", {
                "name":          fp.name,
                "path":          str(fp.parent),
                "size":          feats["file_size"],
                "entropy":       feats["overall_entropy"],
                "h_ratio":       feats["high_entropy_ratio"],
                "prob":          prob,
                "status":        status,
                "magic":         feats.get("_magic_format", "-"),
                "crypto":        crypto_display,
                "crypto_algo":   crypto_algo,
                "crypto_conf":   crypto_conf,
                "crypto_risk":   crypto_risk,
                "crypto_evidence": crypto_evidence,
                "crypto_signals": crypto_signals,
                "crypto_candidates": crypto_candidates,
                "crypto_fused_display": crypto_fused,
                "crypto_abstain": crypto_abstain,
                "crypto_family_probs": crypto_family_probs,
                "crypto_ml_src": crypto_ml_src,
                "crypto_fusion": crypto_fusion,
            }, i + 1, len(paths)))
        except Exception as exc:
            result_q.put(("ERR", str(fp.name), str(exc), i + 1, len(paths)))
    result_q.put(("DONE", len(paths)))


# ─────────────────────────────────────────────────────────────────────────────
# Real-time Watchdog handler
# ─────────────────────────────────────────────────────────────────────────────

class RealtimeRansomwareHandler(FileSystemEventHandler):
    """
    Watchdog event handler — phân tích file ngay khi được tạo hoặc sửa.

    Tính năng:
      - Bỏ qua extension tạm thời (.tmp, .crdownload)
      - Debounce 0.3s để chờ file ghi xong
      - Chống spam scan cùng 1 file trong 1 giây (lock + dict)
      - total=0 trong queue để GUI phân biệt với batch scan
    """

    def __init__(self, model, result_q: queue.Queue,
                 extensions_to_ignore=('.tmp', '.crdownload')):
        self.model = model
        self.result_q = result_q
        self.extensions_to_ignore = extensions_to_ignore
        self.scanned_count = 0
        self._recent_scans: dict[Path, float] = {}
        self._lock = threading.Lock()

    def process_file(self, filepath: str):
        fp = Path(filepath)
        if (not fp.is_file()
                or fp.suffix in self.extensions_to_ignore
                or fp.name.startswith('.')):
            return

        now = time.time()
        with self._lock:
            if fp in self._recent_scans and now - self._recent_scans[fp] < 1.0:
                return
            self._recent_scans[fp] = now

        # Debounce: chờ file ghi xong
        time.sleep(0.3)
        try:
            feats  = analyze_real_file(str(fp), record_temporal=True)
            row    = [feats[col] for col in FEATURE_COLUMNS]
            X      = np.array([row])
            pred   = self.model.predict(X)[0]
            prob   = self.model.predict_proba(X)[0][1]
            status = "RANSOMWARE" if pred == 1 else "SAFE"

            # === BỘ LỌC CỦA MINH (KIỂM DUYỆT BỞI AI) ===
            crypto_display = feats.get("_crypto_display", "?")
            crypto_algo = feats.get("_crypto_algorithm", "UNKNOWN")
            crypto_conf = feats.get("_crypto_confidence", 0.0)
            crypto_risk = feats.get("_crypto_risk", "UNKNOWN")
            crypto_evidence = feats.get("_crypto_evidence", [])
            crypto_signals = dict(feats.get("_crypto_signal_details") or {})
            crypto_candidates = dict(feats.get("_crypto_candidate_scores") or {})
            crypto_fused = feats.get("_crypto_fused_display", "?")
            crypto_abstain = feats.get("_crypto_abstain", False)
            crypto_family_probs = dict(feats.get("_crypto_family_probs") or {})
            crypto_ml_src = feats.get("_crypto_ml_source", "?")
            crypto_fusion = dict(feats.get("_crypto_fusion") or {})
            
            # Nếu AI phán là SAFE, ghi đè toàn bộ kết quả của Crypto Detector
            if status == "SAFE":
                crypto_display = "NOT_ENCRYPTED"
                crypto_algo = "NOT_ENCRYPTED"
                crypto_risk = "LOW"
                crypto_evidence = ["Mô hình AI đánh giá file an toàn (SAFE). Bỏ qua nhận diện thuật toán mã hóa."]
                crypto_signals.clear()
                crypto_candidates.clear()
                crypto_fused = "Không áp dụng (AI đánh giá SAFE)"
                crypto_abstain = False
                crypto_family_probs.clear()
                crypto_ml_src = "—"
                crypto_fusion.clear()
            # ============================================

            self.scanned_count += 1
            self.result_q.put(("ROW", {
                "name":          fp.name,
                "path":          str(fp.parent),
                "size":          feats["file_size"],
                "entropy":       feats["overall_entropy"],
                "h_ratio":       feats["high_entropy_ratio"],
                "prob":          prob,
                "status":        status,
                "magic":         feats.get("_magic_format", "-"),
                "crypto":        crypto_display,
                "crypto_algo":   crypto_algo,
                "crypto_conf":   crypto_conf,
                "crypto_risk":   crypto_risk,
                "crypto_evidence": crypto_evidence,
                "crypto_signals": crypto_signals,
                "crypto_candidates": crypto_candidates,
                "crypto_fused_display": crypto_fused,
                "crypto_abstain": crypto_abstain,
                "crypto_family_probs": crypto_family_probs,
                "crypto_ml_src": crypto_ml_src,
                "crypto_fusion": crypto_fusion,
            }, self.scanned_count, 0))   # total=0 → phân biệt realtime
        except Exception as exc:
            self.result_q.put(("ERR", str(fp.name), str(exc), self.scanned_count, 0))

    def on_created(self, event):
        if not event.is_directory:
            threading.Thread(
                target=self.process_file,
                args=(event.src_path,),
                daemon=True
            ).start()

    def on_modified(self, event):
        if not event.is_directory:
            threading.Thread(
                target=self.process_file,
                args=(event.src_path,),
                daemon=True
            ).start()

    def on_moved(self, event):
        if event.is_directory:
            return
        try:
            get_temporal_tracker().record_rename()
        except Exception:
            pass
        dest = getattr(event, "dest_path", None) or getattr(event, "src_path", None)
        if dest:
            threading.Thread(
                target=self.process_file,
                args=(dest,),
                daemon=True
            ).start()