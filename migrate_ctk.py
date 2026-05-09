import re
from pathlib import Path

file_path = Path("gui/app.py")
content = file_path.read_text(encoding="utf-8")

# Thêm import customtkinter
content = re.sub(
    r"import tkinter as tk\nfrom tkinter import ttk, filedialog, messagebox",
    "import tkinter as tk\nfrom tkinter import ttk, filedialog, messagebox\nimport customtkinter as ctk\n\nctk.set_appearance_mode('Dark')\nctk.set_default_color_theme('blue')",
    content
)

# Đổi class base
content = content.replace("class RansomwareGUI(tk.Tk):", "class RansomwareGUI(ctk.CTk):")

# Đổi frame chính
content = content.replace("tk.Frame", "ctk.CTkFrame")
content = content.replace("tk.Label", "ctk.CTkLabel")
content = content.replace("tk.Button", "ctk.CTkButton")
content = content.replace("tk.Entry", "ctk.CTkEntry")
content = content.replace("tk.Toplevel", "ctk.CTkToplevel")
content = content.replace("tk.Canvas", "ctk.CTkCanvas")

# Regex làm sạch thuộc tính cũ không tương thích với CTk
# ctk.CTkFrame không dùng bg=
content = re.sub(r",\s*bg=([a-zA-Z0-9_\"'#]+)", r", fg_color=\1", content)
# ctk.CTkLabel không dùng fg=
content = re.sub(r",\s*fg=([a-zA-Z0-9_\"'#]+)", r", text_color=\1", content)
# Xóa bd=0, relief="flat", highlightthickness=0
content = re.sub(r",\s*bd=0", "", content)
content = re.sub(r",\s*relief=[\"']flat[\"']", "", content)
content = re.sub(r",\s*highlightthickness=0", "", content)
# Xóa activebackground, activeforeground, cursor
content = re.sub(r",\s*activebackground=[a-zA-Z0-9_\"'#]+", "", content)
content = re.sub(r",\s*activeforeground=[a-zA-Z0-9_\"'#]+", "", content)
content = re.sub(r",\s*cursor=[\"']hand2[\"']", ", cursor='hand2'", content)
content = re.sub(r",\s*insertbackground=[a-zA-Z0-9_\"'#]+", "", content)

# Sửa lỗi font trong CTk (thường là font=(family, size, weight))
# FONT_BOLD, FONT_TITLE, v.v. được định nghĩa trong theme.py
# Tkinter hỗ trợ tuple, ctk cũng hỗ trợ tuple.

Path("gui/app.py").write_text(content, encoding="utf-8")
print("Migration done!")
