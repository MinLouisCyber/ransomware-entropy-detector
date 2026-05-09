import sys
import ctypes
import tkinter as tk
from tkinter import messagebox

# =============================================================================
# BẬT CHẾ ĐỘ NÉT CAO (DPI AWARENESS) CHO WINDOWS
# Giúp giao diện Tkinter không bị mờ nhòe trên màn hình 2K/4K có scale
# =============================================================================
try:
    # Dành cho Windows >= 8.1
    ctypes.windll.shcore.SetProcessDpiAwareness(1)
except Exception:
    try:
        # Dành cho các bản Windows cũ hơn
        ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass

# =============================================================================
# ENTRY POINT
# =============================================================================
def main():
    try:
        # Đưa lệnh import vào trong try để bắt luôn cả lỗi thiếu thư viện 
        # hoặc lỗi cú pháp từ các file bên trong thư mục gui/ và core/
        from gui.app import RansomwareGUI
        
        # Khởi tạo và chạy vòng lặp giao diện
        app = RansomwareGUI()
        app.mainloop()
        
    except Exception as e:
        # Bắt mọi lỗi dự phòng và hiển thị hộp thoại cảnh báo xịn xò
        root = tk.Tk()
        root.withdraw()
        error_msg = (
            f"Không thể khởi động ứng dụng:\n\n{e}\n\n"
            "Gợi ý: Hãy chắc chắn bạn đã cài đủ các thư viện yêu cầu. "
            "Chạy lệnh sau trong Terminal:\n"
            "pip install numpy pandas scikit-learn matplotlib seaborn scipy psutil watchdog"
        )
        messagebox.showerror("Lỗi Khởi Động (Fatal Error)", error_msg)
        root.destroy()
        sys.exit(1)

if __name__ == "__main__":
    main()