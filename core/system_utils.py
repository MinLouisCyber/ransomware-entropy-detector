"""
core/system_utils.py
====================
MODULE 0 — Tiện ích hệ thống
  - check_admin_privileges(): kiểm tra quyền Admin/root
  - set_process_priority_low(): hạ độ ưu tiên CPU của tiến trình
"""

import sys
import os
import ctypes


def check_admin_privileges() -> bool:
    """
    Kiểm tra xem script có đang chạy với quyền Administrator (Windows)
    hoặc root (Linux/macOS) không.

    Returns:
        bool: True nếu có đủ quyền, False nếu không.
    """
    try:
        if sys.platform == 'win32':
            return ctypes.windll.shell32.IsUserAnAdmin() != 0
        else:
            return os.geteuid() == 0
    except Exception:
        return False


def set_process_priority_low():
    """
    Hạ độ ưu tiên của tiến trình xuống mức BELOW_NORMAL để không chiếm
    CPU và không làm ảnh hưởng trải nghiệm người dùng trong lúc quét.

    Dùng thư viện psutil (cross-platform). Nếu chưa cài thì bỏ qua.
    """
    try:
        import psutil
        p = psutil.Process(os.getpid())
        if sys.platform == 'win32':
            p.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
        else:
            p.nice(10)   # UNIX nice value 10 = dưới mức bình thường
        print("  [SYS] Đã đặt process priority → BELOW_NORMAL (không làm treo máy)")
    except ImportError:
        print("  [SYS] Gợi ý: cài psutil để tự động hạ priority: pip install psutil")
    except Exception as e:
        print(f"  [SYS] Không thể thay đổi priority: {e}")
