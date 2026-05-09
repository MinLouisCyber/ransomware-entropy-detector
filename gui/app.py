import json
import os
import threading
import queue
import time
from datetime import datetime
from pathlib import Path
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import customtkinter as ctk

ctk.set_appearance_mode('Dark')
ctk.set_default_color_theme('blue')

import numpy as np

from core.dataset import FEATURE_COLUMNS
from core.model import MODEL_PATH, load_model
from gui.theme import (
    BG_DARK, BG_MID, BG_LIGHT, BORDER, BORDER_HL,
    ACCENT_BLUE, ACCENT_RED, ACCENT_GRN, ACCENT_YLW, ACCENT_CYAN,
    TEXT_PRI, TEXT_SEC, TEXT_DIM,
    FONT_TITLE, FONT_MONO, FONT_MONO_S, FONT_BOLD, FONT_REG, FONT_SMALL,
    _fmt_size, _entropy_bar
)
from gui.workers import _scan_worker, _WATCHDOG_OK
from gui.export import export_report_png

if _WATCHDOG_OK:
    from watchdog.observers import Observer
    from gui.workers import RealtimeRansomwareHandler

class RansomwareGUI(ctk.CTk):
    """Dark-theme GUI for the Ransomware Entropy Detector."""

    def __init__(self):
        super().__init__()
        self.title("Ransomware Shield Console")
        self.geometry("1360x840")
        self.minsize(1080, 680)
        self.configure(bg=BG_DARK)
        self.protocol("WM_DELETE_WINDOW", self._on_close)

        self._model         = None
        self._scan_thread   = None
        self._observer      = None
        self._stop_evt      = threading.Event()
        self._result_q      = queue.Queue()
        self._rows: list[dict] = []
        self._scan_dir      = str(Path.home())

        self._configure_styles()
        self._build_ui()
        self._load_model_async()

        # Poll queue every 120ms
        self.after(120, self._poll_queue)

    # ── Style ─────────────────────────────────────────────────────────────────

    def _configure_styles(self):
        style = ttk.Style(self)
        style.theme_use("default")

        # Treeview
        style.configure("Dark.Treeview",
            background="#10182c", foreground=TEXT_PRI,
            fieldbackground="#10182c", rowheight=28,
            font=FONT_MONO_S, bordercolor=BORDER,
            borderwidth=0)
        style.configure("Dark.Treeview.Heading",
            background="#18233d", foreground=ACCENT_CYAN,
            font=("Segoe UI Semibold", 9, "bold"))
        style.map("Dark.Treeview",
            background=[("selected", "#275ab5")],
            foreground=[("selected", TEXT_PRI)])

        # Notebook tabs
        style.configure("Dark.TNotebook",
            background=BG_DARK, borderwidth=0, tabmargins=0)
        style.configure("Dark.TNotebook.Tab",
            background="#111b31", foreground=TEXT_SEC,
            font=("Segoe UI", 9, "bold"),
            padding=[18, 8], borderwidth=0)
        style.map("Dark.TNotebook.Tab",
            background=[("selected", "#1d2d52")],
            foreground=[("selected", ACCENT_CYAN)])

        # Progress bar
        style.configure("Danger.Horizontal.TProgressbar",
            troughcolor="#131f38", background=ACCENT_CYAN,
            bordercolor=BORDER, lightcolor=ACCENT_CYAN, darkcolor=ACCENT_CYAN,
            thickness=10)

        # Scrollbar
        style.configure("Dark.Vertical.TScrollbar",
            background=BG_LIGHT, troughcolor=BG_DARK,
            arrowcolor=TEXT_SEC)
        style.configure("Dark.Horizontal.TScrollbar",
            background=BG_LIGHT, troughcolor=BG_DARK,
            arrowcolor=TEXT_SEC)

    # ── UI Build ──────────────────────────────────────────────────────────────

    def _build_ui(self):
        # ── Top command bar ───────────────────────────────────────────
        hdr = ctk.CTkFrame(self, fg_color="#0b1324", height=62, corner_radius=0)
        hdr.pack(fill="x", side="top", padx=0, pady=0)
        hdr.pack_propagate(False)

        title_box = ctk.CTkFrame(hdr, fg_color="#111d34")
        title_box.pack(side="left", padx=14, pady=10)
        ctk.CTkLabel(
            title_box,
            text="RANSOMWARE SHIELD CONSOLE",
            fg_color="#111d34",
            text_color=ACCENT_CYAN,
            font=("Segoe UI Semibold", 14, "bold")
        ).pack(side="left", padx=12, pady=7)

        self._lbl_model = ctk.CTkLabel(
            hdr, text="Loading AI model...",
            fg_color="#0b1324", text_color=ACCENT_YLW,
            font=("Segoe UI", 10, "bold")
        )
        self._lbl_model.pack(side="right", padx=16)

        # ── Main area ────────────────────────────────────────────────
        main = ctk.CTkFrame(self, fg_color=BG_DARK)
        main.pack(fill="both", expand=True, padx=14, pady=(14, 8))

        # Left sidebar (control center)
        self._build_sidebar(main)

        # Right content area (analytics workspace)
        self._build_content(main)

        # ── Bottom status + progress bar ─────────────────────────────
        self._build_statusbar()

    def _build_sidebar(self, parent):
        sidebar = ctk.CTkFrame(parent, fg_color="#0f192d", width=296, corner_radius=14)
        sidebar.pack(side="left", fill="y", padx=(0, 12))
        sidebar.pack_propagate(False)

        ctk.CTkLabel(
            sidebar, text="CONTROL CENTER",
            fg_color="#0f192d", text_color=ACCENT_CYAN,
            font=("Segoe UI Semibold", 12, "bold")
        ).pack(anchor="w", padx=14, pady=(12, 2))
        ctk.CTkLabel(
            sidebar, text="Directory, scan mode, and protection commands",
            fg_color="#0f192d", text_color=TEXT_DIM, font=FONT_SMALL
        ).pack(anchor="w", padx=14, pady=(0, 8))

        # Current path display
        self._var_dir = tk.StringVar(value=self._scan_dir)
        frm_path = ctk.CTkFrame(sidebar, fg_color="#172441", border_width=1, border_color=BORDER_HL)
        frm_path.pack(fill="x", padx=12, pady=(2, 8))
        ctk.CTkLabel(
            frm_path, text="SCAN TARGET",
            fg_color="#172441", text_color=TEXT_DIM,
            font=("Segoe UI", 9, "bold")
        ).pack(anchor="w", padx=8, pady=(5, 0))
        ctk.CTkLabel(
            frm_path, textvariable=self._var_dir, fg_color="#172441",
            text_color=TEXT_PRI, font=FONT_MONO_S, wraplength=252,
            justify="left", anchor="w"
        ).pack(fill="x", padx=8, pady=(0, 6))

        # Browse button
        ctk.CTkButton(sidebar, text="Browse Folder", fg_color="#1c2b4d", hover_color="#24375f",
                  text_color=TEXT_PRI, font=FONT_REG, cursor='hand2',
                  command=self._browse_dir
                  ).pack(fill="x", padx=12, pady=2, ipady=6)

        # Separator
        ctk.CTkFrame(sidebar, fg_color=BORDER, height=1).pack(fill="x", padx=12, pady=10)

        # Directory tree
        frm_tree = ctk.CTkFrame(sidebar, fg_color="#0f192d")
        frm_tree.pack(fill="both", expand=True, padx=12)

        self._dir_tree = ttk.Treeview(frm_tree, style="Dark.Treeview",
                                      selectmode="browse", show="tree")
        vsb = ttk.Scrollbar(frm_tree, orient="vertical",
                            style="Dark.Vertical.TScrollbar",
                            command=self._dir_tree.yview)
        self._dir_tree.configure(yscrollcommand=vsb.set)
        self._dir_tree.pack(side="left", fill="both", expand=True)
        vsb.pack(side="right", fill="y")

        self._dir_tree.bind("<Double-1>", self._on_tree_select)
        self._populate_dir_tree(self._scan_dir)

        # Action buttons
        ctk.CTkFrame(sidebar, fg_color=BORDER, height=1).pack(fill="x", padx=12, pady=10)

        ctk.CTkButton(sidebar, text="Quick Scan", fg_color="#2a66c9", hover_color="#2f77ea",
                  text_color="white", font=FONT_BOLD, cursor='hand2',
                  command=lambda: self._start_scan(quick=True)
                  ).pack(fill="x", padx=12, pady=3, ipady=8)

        ctk.CTkButton(sidebar, text="Full Scan", fg_color="#1c2b4d", hover_color="#24375f",
                  text_color=TEXT_PRI, font=FONT_BOLD, cursor='hand2',
                  command=lambda: self._start_scan(quick=False)
                  ).pack(fill="x", padx=12, pady=3, ipady=8)

        ctk.CTkButton(sidebar, text="Real-time Protection", fg_color="#0f8a65", hover_color="#12a177",
                  text_color="white", font=FONT_BOLD, cursor='hand2',
                  command=self._start_realtime_scan
                  ).pack(fill="x", padx=12, pady=3, ipady=8)

        ctk.CTkButton(sidebar, text="Stop", fg_color="#2a2130", hover_color="#362743",
                  text_color="#ff8aa0", font=FONT_BOLD, cursor='hand2',
                  command=self._stop_scan
                  ).pack(fill="x", padx=12, pady=(3, 12), ipady=6)

    def _build_content(self, parent):
        content = ctk.CTkFrame(parent, fg_color=BG_DARK, corner_radius=14)
        content.pack(side="right", fill="both", expand=True)

        # ── KPI cards ────────────────────────────────────────────────
        stats_bar = ctk.CTkFrame(content, fg_color="#0f192d", height=92, corner_radius=14)
        stats_bar.pack(fill="x", side="top", pady=(0, 10))
        stats_bar.pack_propagate(False)

        self._stat_vars = {}
        stat_defs = [
            ("total",   "FILES ANALYZED", "0", TEXT_PRI),
            ("safe",    "SAFE", "0", ACCENT_GRN),
            ("ransom",  "THREATS", "0", ACCENT_RED),
            ("avg_h",   "AVG ENTROPY", "—", ACCENT_YLW),
            ("elapsed", "ELAPSED", "—", ACCENT_CYAN),
        ]
        for key, label, init, color in stat_defs:
            frm = ctk.CTkFrame(stats_bar, fg_color="#162643", border_width=1, border_color=BORDER_HL)
            frm.pack(side="left", padx=8, pady=10, ipadx=16, ipady=5)
            var = tk.StringVar(value=init)
            self._stat_vars[key] = var
            ctk.CTkLabel(frm, textvariable=var, fg_color=BG_LIGHT, text_color=color,
                     font=("Segoe UI Semibold", 22, "bold")).pack()
            ctk.CTkLabel(frm, text=label, fg_color=BG_LIGHT, text_color=TEXT_DIM,
                     font=("Segoe UI", 9, "bold")).pack()

        # ── Action toolbar ────────────────────────────────────────────
        toolbar = ctk.CTkFrame(content, fg_color="#0f192d", corner_radius=12)
        toolbar.pack(fill="x", padx=4, pady=(0, 8), ipady=4)

        ctk.CTkLabel(toolbar, text="Filter", fg_color="#0f192d", text_color=TEXT_SEC,
                 font=("Segoe UI", 10, "bold")).pack(side="left", padx=(10, 6))
        self._search_var = tk.StringVar()
        self._search_var.trace_add("write", self._on_search)
        search_entry = ctk.CTkEntry(toolbar, textvariable=self._search_var, fg_color="#172441",
                                text_color=TEXT_PRI, font=FONT_MONO_S, width=320,
                                placeholder_text="type filename, path, or status...")
        search_entry.pack(side="left", ipady=5, ipadx=6)

        # Export PNG button
        ctk.CTkButton(toolbar, text="Export PNG", fg_color="#1f4f9b", hover_color="#285fba",
                  text_color="white", font=FONT_BOLD, cursor='hand2',
                  command=self._export_png
                  ).pack(side="right", padx=8, ipady=6, ipadx=12)

        # Export CSV button
        ctk.CTkButton(toolbar, text="Export CSV", fg_color="#172441", hover_color="#20345a",
                  text_color=TEXT_PRI, font=FONT_BOLD, cursor='hand2',
                  command=self._export_csv
                  ).pack(side="right", padx=4, ipady=6, ipadx=10)

        # ── Notebook: các tab kết quả ─────────────────────────────────
        nb_frame = ctk.CTkFrame(content, fg_color=BG_DARK)
        nb_frame.pack(fill="both", expand=True, padx=2, pady=(2, 0))

        self._notebook = ttk.Notebook(nb_frame, style="Dark.TNotebook")
        self._notebook.pack(fill="both", expand=True)

        # Tab labels (updated dynamically)
        self._tab_titles = {
            "all":    "All Results (0)",
            "ransom": "Threats (0)",
            "safe":   "Safe Files (0)",
            "report": "Entropy Analytics",
            "crypto": "Crypto / Forensics",
        }

        # Frame containers
        self._tab_all    = ctk.CTkFrame(self._notebook, fg_color=BG_DARK)
        self._tab_ransom = ctk.CTkFrame(self._notebook, fg_color=BG_DARK)
        self._tab_safe   = ctk.CTkFrame(self._notebook, fg_color=BG_DARK)
        self._tab_report = ctk.CTkFrame(self._notebook, fg_color=BG_MID)
        self._tab_crypto = ctk.CTkFrame(self._notebook, fg_color=BG_MID)

        self._notebook.add(self._tab_all,    text=self._tab_titles["all"])
        self._notebook.add(self._tab_ransom, text=self._tab_titles["ransom"])
        self._notebook.add(self._tab_safe,   text=self._tab_titles["safe"])
        self._notebook.add(self._tab_report, text=self._tab_titles["report"])
        self._notebook.add(self._tab_crypto, text=self._tab_titles["crypto"])

        # Build treeviews inside each tab
        self._table        = self._make_result_treeview(self._tab_all)
        self._tbl_ransom   = self._make_result_treeview(self._tab_ransom, ransom_only=True)
        self._tbl_safe     = self._make_result_treeview(self._tab_safe,   safe_only=True)

        self._table.bind("<Double-1>",      self._on_row_detail)
        self._tbl_ransom.bind("<Double-1>", self._on_row_detail)
        self._tbl_safe.bind("<Double-1>",   self._on_row_detail)

        # Entropy report canvas (rebuilt after each scan)
        self._report_canvas_frame = ctk.CTkFrame(self._tab_report, fg_color=BG_MID)
        self._report_canvas_frame.pack(fill="both", expand=True)
        self._draw_report_placeholder()

        # Crypto report canvas (rebuilt after each scan)
        self._crypto_canvas_frame = ctk.CTkFrame(self._tab_crypto, fg_color=BG_MID)
        self._crypto_canvas_frame.pack(fill="both", expand=True)
        self._draw_crypto_placeholder()

    # ── Per-tab treeview factory ──────────────────────────────────────────────

    def _make_result_treeview(self, parent, ransom_only=False, safe_only=False):
        """Create a styled result treeview inside parent frame."""
        cols = ("idx", "name", "path", "size", "entropy",
                "h_ratio", "prob", "cipher", "magic", "status")
        col_cfg = {
            "idx":     ("#",          50,  "center"),
            "name":    ("File Name",  185, "w"),
            "path":    ("Directory",  200, "w"),
            "size":    ("Size",        70, "center"),
            "entropy": ("Entropy",     75, "center"),
            "h_ratio": ("H>7 Ratio",  75, "center"),
            "prob":    ("RF Prob",     70, "center"),
            "cipher":  ("Cipher 🔐",   120, "center"),
            "magic":   ("Format",     105, "w"),
            "status":  ("Status",      90, "center"),
        }
        frame = ctk.CTkFrame(parent, fg_color=BG_DARK)
        frame.pack(fill="both", expand=True)

        tv = ttk.Treeview(frame, columns=cols, show="headings",
                          style="Dark.Treeview", selectmode="extended")
        for cid, (heading, width, anchor) in col_cfg.items():
            tv.heading(cid, text=heading,
                       command=lambda c=cid, t=tv: self._sort_treeview(t, c))
            tv.column(cid, width=width, minwidth=40,
                      anchor=anchor, stretch=(cid == "path"))

        # Tag colours
        tv.tag_configure("ransom",   background="#2d1114", foreground="#ffa0a0")
        tv.tag_configure("safe",     background="#0d1117", foreground="#e6edf3")
        tv.tag_configure("safe_alt", background="#121820", foreground="#e6edf3")
        tv.tag_configure("err",      background="#1c1500", foreground="#e3b341")

        vsb = ttk.Scrollbar(frame, orient="vertical",
                            style="Dark.Vertical.TScrollbar",
                            command=tv.yview)
        hsb = ttk.Scrollbar(frame, orient="horizontal",
                            style="Dark.Horizontal.TScrollbar",
                            command=tv.xview)
        tv.configure(yscrollcommand=vsb.set, xscrollcommand=hsb.set)
        tv.grid(row=0, column=0, sticky="nsew")
        vsb.grid(row=0, column=1, sticky="ns")
        hsb.grid(row=1, column=0, sticky="ew")
        frame.rowconfigure(0, weight=1)
        frame.columnconfigure(0, weight=1)
        return tv

    # ── Entropy report panel ──────────────────────────────────────────────────

    def _draw_report_placeholder(self):
        """Show a placeholder message inside the Entropy Report tab."""
        for w in self._report_canvas_frame.winfo_children():
            w.destroy()
        ctk.CTkLabel(self._report_canvas_frame,
                 text="📊  Chưa có dữ liệu.\nHãy chạy Quick Scan hoặc Full Scan trước.", fg_color=BG_MID, text_color=TEXT_DIM, font=("Consolas", 12),
                 justify="center").pack(expand=True, pady=60)

    def _draw_entropy_report(self):
        """Vẽ bảng thống kê entropy vào tab Entropy Report."""
        for w in self._report_canvas_frame.winfo_children():
            w.destroy()

        rows = self._rows
        if not rows:
            self._draw_report_placeholder()
            return

        safe_rows   = [r for r in rows if r["status"] == "SAFE"]
        ransom_rows = [r for r in rows if r["status"] == "RANSOMWARE"]
        total = len(rows)

        def avg(lst, key): return sum(x[key] for x in lst) / max(len(lst), 1)
        def mx(lst, key):  return max((x[key] for x in lst), default=0)
        def mn(lst, key):  return min((x[key] for x in lst), default=0)

        # ── Header ────────────────────────────────────────────────────
        hdr = ctk.CTkFrame(self._report_canvas_frame, fg_color="#161b22", height=46)
        hdr.pack(fill="x")
        hdr.pack_propagate(False)
        ctk.CTkLabel(hdr, text="📊  ENTROPY REPORT — Phân tích chi tiết sau quét", fg_color="#161b22", text_color=ACCENT_BLUE,
                 font=("Consolas", 11, "bold")).pack(side="left", padx=14, pady=10)
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        ctk.CTkLabel(hdr, text=ts, fg_color="#161b22", text_color=TEXT_DIM,
                 font=FONT_MONO_S).pack(side="right", padx=14)

        # ── 2-column layout ───────────────────────────────────────────
        body = ctk.CTkFrame(self._report_canvas_frame, fg_color=BG_MID)
        body.pack(fill="both", expand=True, padx=4, pady=4)

        left  = ctk.CTkFrame(body, fg_color=BG_MID)
        right = ctk.CTkFrame(body, fg_color=BG_MID)
        left.pack(side="left", fill="both", expand=True, padx=4)
        right.pack(side="right", fill="both", expand=True, padx=4)

        # ── LEFT: RANSOMWARE stats card ───────────────────────────────
        self._report_card(left,
            title="⚠️  RANSOMWARE FILES",
            title_col=ACCENT_RED,
            rows_data=[
                ("Số file",        str(len(ransom_rows)),   ACCENT_RED),
                ("Tỷ lệ",          f"{len(ransom_rows)/max(total,1):.1%}", ACCENT_RED),
                ("Entropy TB",     f"{avg(ransom_rows,'entropy'):.4f} bits", ACCENT_YLW),
                ("Entropy MAX",    f"{mx(ransom_rows,'entropy'):.4f} bits",  ACCENT_YLW),
                ("Entropy MIN",    f"{mn(ransom_rows,'entropy'):.4f} bits",  ACCENT_YLW),
                ("Block H>7 TB",   f"{avg(ransom_rows,'h_ratio'):.1%}",     TEXT_PRI),
                ("RF Prob TB",     f"{avg(ransom_rows,'prob'):.1%}",         TEXT_PRI),
            ])

        ctk.CTkFrame(left, fg_color=BORDER, height=1).pack(fill="x", pady=8)

        # ── LEFT: SAFE stats card ─────────────────────────────────────
        self._report_card(left,
            title="✅  SAFE FILES",
            title_col=ACCENT_GRN,
            rows_data=[
                ("Số file",        str(len(safe_rows)),    ACCENT_GRN),
                ("Tỷ lệ",          f"{len(safe_rows)/max(total,1):.1%}", ACCENT_GRN),
                ("Entropy TB",     f"{avg(safe_rows,'entropy'):.4f} bits", ACCENT_YLW),
                ("Entropy MAX",    f"{mx(safe_rows,'entropy'):.4f} bits",  ACCENT_YLW),
                ("Entropy MIN",    f"{mn(safe_rows,'entropy'):.4f} bits",  ACCENT_YLW),
                ("Block H>7 TB",   f"{avg(safe_rows,'h_ratio'):.1%}",     TEXT_PRI),
                ("RF Prob TB",     f"{avg(safe_rows,'prob'):.1%}",         TEXT_PRI),
            ])

        # ── RIGHT: Entropy distribution bar chart (canvas) ────────────
        chart_frm = ctk.CTkFrame(right, fg_color=BG_MID)
        chart_frm.pack(fill="x", pady=(0, 8))
        ctk.CTkLabel(chart_frm, text="PHÂN PHỐI ENTROPY (ngưỡng 7.5)", fg_color=BG_MID, text_color=ACCENT_BLUE,
                 font=("Consolas", 8, "bold")).pack(anchor="w", padx=6, pady=(6, 2))

        cv_h, cv_w = 120, 400
        canvas = tk.Canvas(chart_frm, bg="#161b22", height=cv_h,
                           width=cv_w, highlightthickness=0)
        canvas.pack(padx=6, pady=(0, 4))
        self._draw_entropy_bars(canvas, rows, cv_w, cv_h)

        # ── RIGHT: Top 10 highest-entropy files ───────────────────────
        ctk.CTkLabel(right, text="🔺  TOP 10 FILE ENTROPY CAO NHẤT", fg_color=BG_MID, text_color=ACCENT_YLW,
                 font=("Consolas", 8, "bold")).pack(anchor="w", padx=6, pady=(8, 2))

        top10 = sorted(rows, key=lambda r: r["entropy"], reverse=True)[:10]
        top_tv = ttk.Treeview(right,
                              columns=("rank", "name", "entropy", "status"),
                              show="headings", style="Dark.Treeview",
                              height=10)
        top_tv.heading("rank",    text="#")
        top_tv.heading("name",    text="File")
        top_tv.heading("entropy", text="Entropy")
        top_tv.heading("status",  text="Status")
        top_tv.column("rank",    width=30,  anchor="center")
        top_tv.column("name",    width=220, anchor="w")
        top_tv.column("entropy", width=80,  anchor="center")
        top_tv.column("status",  width=90,  anchor="center")
        top_tv.tag_configure("r", background="#2d1114", foreground="#ffa0a0")
        top_tv.tag_configure("s", background="#0d1117", foreground="#e6edf3")
        for i, r in enumerate(top10, 1):
            tag = "r" if r["status"] == "RANSOMWARE" else "s"
            top_tv.insert("", "end",
                values=(i, r["name"][:30], f'{r["entropy"]:.4f}', r["status"]),
                tags=(tag,))
        top_tv.pack(padx=6, pady=2, fill="x")

    # ── Crypto / Forensics report panel ───────────────────────────────────────

    def _draw_crypto_placeholder(self):
        """Placeholder cho tab Crypto / Forensics khi chưa có dữ liệu."""
        for w in self._crypto_canvas_frame.winfo_children():
            w.destroy()
        ctk.CTkLabel(
            self._crypto_canvas_frame,
            text="🔐  Chưa có dữ liệu crypto.\nHãy chạy Quick Scan hoặc Full Scan trước.",
            fg_color=BG_MID,
            text_color=TEXT_DIM,
            font=("Consolas", 12),
            justify="center",
        ).pack(expand=True, pady=60)

    def _draw_crypto_report(self):
        """Tổng hợp thống kê crypto-forensics (gợi ý thuật toán/nhóm) sau khi quét."""
        for w in self._crypto_canvas_frame.winfo_children():
            w.destroy()

        rows = self._rows
        if not rows:
            self._draw_crypto_placeholder()
            return

        # Chỉ thống kê meaningful: ưu tiên các file bị gán RANSOMWARE
        threat_rows = [r for r in rows if r.get("status") == "RANSOMWARE"]
        base = threat_rows if threat_rows else rows

        def _norm(s: str) -> str:
            return (s or "").strip() or "—"

        by_algo: dict[str, int] = {}
        by_fused: dict[str, int] = {}
        by_risk: dict[str, int] = {}
        abstain_c = 0
        for r in base:
            algo = _norm(str(r.get("crypto_algo") or r.get("crypto") or "—"))
            fused = _norm(str(r.get("crypto_fused_display") or "—"))
            risk = _norm(str(r.get("crypto_risk") or "—"))
            by_algo[algo] = by_algo.get(algo, 0) + 1
            by_fused[fused] = by_fused.get(fused, 0) + 1
            by_risk[risk] = by_risk.get(risk, 0) + 1
            if bool(r.get("crypto_abstain")):
                abstain_c += 1

        hdr = ctk.CTkFrame(self._crypto_canvas_frame, fg_color="#161b22", height=46)
        hdr.pack(fill="x")
        hdr.pack_propagate(False)
        scope = "THREATS" if threat_rows else "ALL FILES"
        ctk.CTkLabel(
            hdr,
            text=f"🔐  CRYPTO / FORENSICS REPORT — tổng hợp ({scope})",
            fg_color="#161b22",
            text_color=ACCENT_BLUE,
            font=("Consolas", 11, "bold"),
        ).pack(side="left", padx=14, pady=10)
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        ctk.CTkLabel(
            hdr, text=ts, fg_color="#161b22",
            text_color=TEXT_DIM, font=FONT_MONO_S
        ).pack(side="right", padx=14)

        body = ctk.CTkFrame(self._crypto_canvas_frame, fg_color=BG_MID)
        body.pack(fill="both", expand=True, padx=4, pady=4)

        # Summary strip
        sum_fr = ctk.CTkFrame(body, fg_color="#0f192d", corner_radius=10)
        sum_fr.pack(fill="x", padx=6, pady=(6, 10))
        total_n = len(base)
        ctk.CTkLabel(
            sum_fr,
            text=f"Files summarized: {total_n}  |  abstain: {abstain_c}  |  note: crypto-forensics là gợi ý thống kê, không phải giải mã",
            fg_color="#0f192d",
            text_color=TEXT_DIM,
            font=("Segoe UI", 9),
        ).pack(anchor="w", padx=12, pady=10)

        # 2-column layout
        left = ctk.CTkFrame(body, fg_color=BG_MID)
        right = ctk.CTkFrame(body, fg_color=BG_MID)
        left.pack(side="left", fill="both", expand=True, padx=(6, 4))
        right.pack(side="right", fill="both", expand=True, padx=(4, 6))

        def _mk_count_table(parent, title: str, items: list[tuple[str, int]]):
            box = ctk.CTkFrame(parent, fg_color=BG_LIGHT, corner_radius=10)
            box.pack(fill="both", expand=True, pady=(0, 10))
            ctk.CTkLabel(
                box, text=title, fg_color=BG_LIGHT,
                text_color=ACCENT_CYAN, font=("Consolas", 9, "bold")
            ).pack(anchor="w", padx=10, pady=(10, 6))
            tv = ttk.Treeview(
                box,
                columns=("k", "v"),
                show="headings",
                style="Dark.Treeview",
                height=10,
            )
            tv.heading("k", text="Label")
            tv.heading("v", text="Count")
            tv.column("k", width=280, anchor="w")
            tv.column("v", width=70, anchor="center")
            for k, v in items[:24]:
                tv.insert("", "end", values=(k[:64], v))
            tv.pack(fill="both", expand=True, padx=10, pady=(0, 10))
            return tv

        algo_items = sorted(by_algo.items(), key=lambda kv: (-kv[1], kv[0]))
        fused_items = sorted(by_fused.items(), key=lambda kv: (-kv[1], kv[0]))
        risk_items = sorted(by_risk.items(), key=lambda kv: (-kv[1], kv[0]))

        _mk_count_table(left, "Heuristic label / Algorithm (crypto_algo)", algo_items)
        _mk_count_table(right, "Fusion display (crypto_fused_display)", fused_items)

        # Risk distribution at bottom
        risk_box = ctk.CTkFrame(body, fg_color=BG_LIGHT, corner_radius=10)
        risk_box.pack(fill="x", padx=6, pady=(0, 6))
        ctk.CTkLabel(
            risk_box, text="Risk distribution (crypto_risk)",
            fg_color=BG_LIGHT, text_color=ACCENT_YLW,
            font=("Consolas", 9, "bold")
        ).pack(anchor="w", padx=10, pady=(10, 6))
        line = ctk.CTkFrame(risk_box, fg_color="transparent")
        line.pack(fill="x", padx=10, pady=(0, 10))
        for k, v in risk_items[:8]:
            chip = ctk.CTkFrame(line, fg_color="#111b31", corner_radius=999)
            chip.pack(side="left", padx=4, pady=2)
            ctk.CTkLabel(
                chip,
                text=f"{k}: {v}",
                fg_color="#111b31",
                text_color=TEXT_PRI,
                font=("Consolas", 9, "bold"),
            ).pack(padx=10, pady=6)

    def _report_card(self, parent, title: str, title_col: str, rows_data: list):
        """Render a stats card (title + key-value rows) into parent frame."""
        card = ctk.CTkFrame(parent, fg_color=BG_LIGHT)
        card.pack(fill="x", pady=(0, 4), padx=2)
        ctk.CTkLabel(card, text=title, fg_color=BG_LIGHT, text_color=title_col,
                 font=("Consolas", 9, "bold")).pack(anchor="w", padx=10, pady=(8, 4))
        ctk.CTkFrame(card, fg_color=BORDER, height=1).pack(fill="x", padx=10)
        for label, val, col in rows_data:
            row_frm = ctk.CTkFrame(card, fg_color=BG_LIGHT)
            row_frm.pack(fill="x", padx=10, pady=1)
            ctk.CTkLabel(row_frm, text=f"{label:<18}", fg_color=BG_LIGHT, text_color=TEXT_SEC, font=FONT_MONO_S).pack(side="left")
            ctk.CTkLabel(row_frm, text=val, fg_color=BG_LIGHT, text_color=col, font=("Consolas", 9, "bold")).pack(side="left")
        ctk.CTkFrame(card, fg_color=BG_LIGHT, height=6).pack()  # padding bottom

    def _draw_entropy_bars(self, canvas, rows, w, h):
        """Draw simple entropy histogram directly on a ctk.CTkCanvas."""
        # Bucket into 16 bins from 0 to 8
        bins = [0] * 16
        for r in rows:
            idx = min(int(r["entropy"] / 8.0 * 16), 15)
            bins[idx] += 1
        max_b = max(bins) or 1
        pad_l, pad_r, pad_t, pad_b = 10, 10, 10, 24
        bar_w = (w - pad_l - pad_r) / 16
        # Draw bars
        for i, cnt in enumerate(bins):
            x0 = pad_l + i * bar_w
            x1 = x0 + bar_w - 2
            bh = (cnt / max_b) * (h - pad_t - pad_b)
            y0 = h - pad_b - bh
            y1 = h - pad_b
            fill = ACCENT_RED if (i / 16 * 8) >= 7.0 else ACCENT_BLUE
            canvas.create_rectangle(x0, y0, x1, y1, fill=fill, outline="")
        # X-axis labels
        for tick in [0, 2, 4, 6, 7, 7.5, 8]:
            xi = pad_l + (tick / 8.0) * (w - pad_l - pad_r)
            canvas.create_text(xi, h - 6, text=str(tick),
                               fill=TEXT_DIM, font=("Consolas", 7))
        # Threshold line at 7.5
        x_th = pad_l + (7.5 / 8.0) * (w - pad_l - pad_r)
        canvas.create_line(x_th, pad_t, x_th, h - pad_b,
                           fill=ACCENT_YLW, dash=(4, 2), width=1)
        canvas.create_text(x_th + 18, pad_t + 4, text="7.5",
                           fill=ACCENT_YLW, font=("Consolas", 7))

    def _build_statusbar(self):
        bar = ctk.CTkFrame(self, fg_color="#0b1324", height=40, corner_radius=10)
        bar.pack(fill="x", side="bottom", padx=14, pady=(0, 10))
        bar.pack_propagate(False)

        self._lbl_status = ctk.CTkLabel(
            bar, text="Ready.", fg_color="#0b1324",
            text_color=TEXT_SEC, font=FONT_MONO_S
        )
        self._lbl_status.pack(side="left", padx=12, pady=6)

        # Progress bar
        self._prog_var = tk.IntVar(value=0)
        self._progress = ttk.Progressbar(bar, variable=self._prog_var,
                                          maximum=100, length=280,
                                          style="Danger.Horizontal.TProgressbar",
                                          mode="determinate")
        self._progress.pack(side="right", padx=12, pady=10)

        self._lbl_prog = ctk.CTkLabel(bar, text="", fg_color=BG_LIGHT, text_color=ACCENT_BLUE,
                                  font=FONT_MONO_S)
        self._lbl_prog.pack(side="right", padx=4)

    # ── Directory tree ────────────────────────────────────────────────────────

    def _populate_dir_tree(self, root_path: str):
        self._dir_tree.delete(*self._dir_tree.get_children())
        try:
            root = Path(root_path)
            parent_node = self._dir_tree.insert(
                "", "end", text=f"📁 {root.name or str(root)}",
                values=[str(root)], open=True, tags=["dir"])
            for child in sorted(root.iterdir()):
                if child.is_dir() and not child.name.startswith('.'):
                    self._dir_tree.insert(
                        parent_node, "end",
                        text=f"📁 {child.name}",
                        values=[str(child)], tags=["dir"])
                elif child.is_file():
                    self._dir_tree.insert(
                        parent_node, "end",
                        text=f"  {child.name}",
                        values=[str(child)], tags=["file"])
        except PermissionError:
            pass

    def _on_tree_select(self, event):
        sel = self._dir_tree.selection()
        if not sel:
            return
        vals = self._dir_tree.item(sel[0], "values")
        if vals:
            p = Path(vals[0])
            if p.is_dir():
                self._scan_dir = str(p)
                self._var_dir.set(self._scan_dir)
                self._populate_dir_tree(self._scan_dir)

    def _browse_dir(self):
        d = filedialog.askdirectory(title="Chọn thư mục quét",
                                    initialdir=self._scan_dir)
        if d:
            self._scan_dir = d
            self._var_dir.set(d)
            self._populate_dir_tree(d)

    # ── Scan ──────────────────────────────────────────────────────────────────

    def _load_model_async(self):
        def _load():
            try:
                m = load_model(MODEL_PATH)
                if m is None:
                    self._lbl_model.configure(
                        text="⚠️ No model found — train first", text_color=ACCENT_YLW)
                    return
                self._model = m
                self._lbl_model.configure(
                    text="✅ Model loaded (19 features)", text_color=ACCENT_GRN)
            except Exception as e:
                self._lbl_model.configure(
                    text=f"❌ {e}", text_color=ACCENT_RED)
        threading.Thread(target=_load, daemon=True).start()

    def _start_scan(self, quick: bool = True):
        if self._model is None:
            messagebox.showwarning(
                "Model chưa sẵn sàng",
                "Chưa có model. Hãy chạy ransomware_entropy_detector.py "
                "để train trước, sau đó mở lại GUI.")
            return

        if self._scan_thread and self._scan_thread.is_alive():
            messagebox.showinfo("Đang quét", "Đang có quá trình quét. Nhấn STOP trước.")
            return

        scan_path = Path(self._scan_dir)
        # Collect files
        if quick:
            # Quick scan: chỉ file trong thư mục hiện tại (không đệ quy)
            files = [p for p in scan_path.iterdir()
                     if p.is_file() and not p.name.startswith('.')]
        else:
            # Full scan: đệ quy toàn bộ
            files = [p for p in scan_path.rglob("*")
                     if p.is_file() and not p.name.startswith('.')]

        if not files:
            messagebox.showinfo("Không có file", "Thư mục không có file nào.")
            return

        # Reset state — clear all 3 treeviews + report
        self._rows.clear()
        for tv in (self._table, self._tbl_ransom, self._tbl_safe):
            tv.delete(*tv.get_children())
        self._draw_report_placeholder()
        self._draw_crypto_placeholder()
        self._stat_vars["total"].set("0")
        self._stat_vars["safe"].set("0")
        self._stat_vars["ransom"].set("0")
        self._stat_vars["avg_h"].set("—")
        self._stat_vars["elapsed"].set("—")
        self._prog_var.set(0)
        # Reset tab titles
        self._notebook.tab(0, text="📋  ALL FILES (0)")
        self._notebook.tab(1, text="⚠️  RANSOMWARE (0)")
        self._notebook.tab(2, text="✅  SAFE (0)")
        self._notebook.select(0)

        mode = "Quick" if quick else "Full"
        self._lbl_status.configure(
            text=f"🔍 {mode} scan: {len(files)} files in {scan_path.name}/...", text_color=ACCENT_BLUE)

        self._stop_evt.clear()
        self._result_q = queue.Queue()
        self._scan_start = time.time()

        self._scan_thread = threading.Thread(
            target=_scan_worker,
            args=(files, self._model, self._result_q, self._stop_evt),
            daemon=True)
        self._scan_thread.start()

    def _start_realtime_scan(self):
        if self._model is None:
            messagebox.showwarning(
                "Model chưa sẵn sàng",
                "Chưa có model. Hãy chạy ransomware_entropy_detector.py để train trước.")
            return

        if not _WATCHDOG_OK:
            messagebox.showwarning(
                "Thiếu thư viện",
                "Chưa cài đặt thư viện watchdog.\nHãy chạy: pip install watchdog")
            return

        if self._observer and self._observer.is_alive():
            messagebox.showinfo("Đang chạy", "Real-time protection đang bật.")
            return
        
        if self._scan_thread and self._scan_thread.is_alive():
            messagebox.showinfo("Đang quét", "Đang có quá trình quét tĩnh. Nhấn STOP trước.")
            return

        scan_path = Path(self._scan_dir)

        # Reset state similar to normal scan
        self._rows.clear()
        for tv in (self._table, self._tbl_ransom, self._tbl_safe):
            tv.delete(*tv.get_children())
        self._draw_report_placeholder()
        self._draw_crypto_placeholder()
        self._stat_vars["total"].set("0")
        self._stat_vars["safe"].set("0")
        self._stat_vars["ransom"].set("0")
        self._stat_vars["avg_h"].set("—")
        self._stat_vars["elapsed"].set("—")
        self._prog_var.set(0)
        self._notebook.tab(0, text="📋  ALL FILES (0)")
        self._notebook.tab(1, text="⚠️  RANSOMWARE (0)")
        self._notebook.tab(2, text="✅  SAFE (0)")
        self._notebook.select(0)

        self._lbl_status.configure(
            text=f"🛡️ Real-time protection ON: monitoring {scan_path.name}/...", text_color=ACCENT_GRN)

        self._stop_evt.clear()
        self._result_q = queue.Queue()
        self._scan_start = time.time()

        handler = RealtimeRansomwareHandler(self._model, self._result_q)
        self._observer = Observer()
        self._observer.schedule(handler, str(scan_path), recursive=True)
        self._observer.start()

    def _stop_scan(self):
        self._stop_evt.set()
        if self._observer and self._observer.is_alive():
            self._observer.stop()
            self._observer.join()
            self._observer = None
        self._lbl_status.configure(text="⏹ Scan / Protection stopped by user.", text_color=ACCENT_YLW)

    # ── Queue polling (runs in main thread via .after()) ──────────────────────

    def _poll_queue(self):
        try:
            while True:
                item = self._result_q.get_nowait()
                self._handle_result(item)
        except queue.Empty:
            pass
        self.after(120, self._poll_queue)

    def _handle_result(self, item):
        kind = item[0]

        if kind == "ROW":
            _, row, done, total = item
            self._rows.append(row)
            idx = len(self._rows)
            # Insert into ALL tab
            self._insert_row_to(self._table, row, idx)
            # Insert into Ransomware or Safe tab
            if row["status"] == "RANSOMWARE":
                ransom_idx = sum(1 for r in self._rows if r["status"] == "RANSOMWARE")
                self._insert_row_to(self._tbl_ransom, row, ransom_idx)
            else:
                safe_idx = sum(1 for r in self._rows if r["status"] == "SAFE")
                self._insert_row_to(self._tbl_safe, row, safe_idx)
            self._update_stats()
            elapsed = time.time() - self._scan_start
            self._stat_vars["elapsed"].set(f"{elapsed:.1f}s")
            
            if total > 0:
                pct = int(done / total * 100) if total else 0
                self._prog_var.set(pct)
                self._lbl_prog.configure(text=f"{done}/{total}")
                self._lbl_status.configure(
                    text=f"🔍 Scanning... {done}/{total}  ({pct}%)", text_color=ACCENT_BLUE)
            else:
                self._prog_var.set(100)
                self._lbl_prog.configure(text=f"{done}")
                self._lbl_status.configure(
                    text=f"🛡️ Real-time monitoring... Analyzed {row['name']}!", text_color=ACCENT_GRN)
                # Show popup if Ransomware detected dynamically
                if row["status"] == "RANSOMWARE":
                    messagebox.showwarning(
                        "⚠️ Cảnh báo Real-time!",
                        f"Phát hiện file bị thay đổi/tạo mới có dấu hiệu Ransomware:\n\n{row['path']}/{row['name']}"
                    )

        elif kind == "ERR":
            _, name, err, done, total = item
            self._table.insert("", "end",
                values=(len(self._rows) + 1, name, "—ERROR—",
                        "—", "—", "—", "—", "—", "—", f"ERR: {err[:40]}"),
                tags=("err",))
            if total > 0:
                pct = int(done / total * 100)
                self._prog_var.set(pct)
                self._lbl_prog.configure(text=f"{done}/{total}")

        elif kind == "DONE":
            total = item[1]
            elapsed = time.time() - self._scan_start
            self._stat_vars["elapsed"].set(f"{elapsed:.2f}s")
            self._prog_var.set(100)
            safe_c   = sum(1 for r in self._rows if r["status"] == "SAFE")
            ransom_c = len(self._rows) - safe_c
            # Update tab titles with counts
            self._notebook.tab(0, text=f"📋  ALL FILES ({total})")
            self._notebook.tab(1, text=f"⚠️  RANSOMWARE ({ransom_c})")
            self._notebook.tab(2, text=f"✅  SAFE ({safe_c})")
            # Build entropy report
            self._draw_entropy_report()
            # Build crypto report
            self._draw_crypto_report()
            # Auto-switch: ransomware tab if threats found, else safe tab
            if ransom_c:
                self._notebook.select(1)
            verdict = f"⚠️ {ransom_c} RANSOMWARE detected!" if ransom_c else "✅ All files safe."
            col = ACCENT_RED if ransom_c else ACCENT_GRN
            self._lbl_status.configure(
                text=f"Scan complete — {total} files in {elapsed:.2f}s. {verdict}", text_color=col)
            if ransom_c:
                messagebox.showwarning(
                    "⚠️ Cảnh báo Ransomware",
                    f"Phát hiện {ransom_c} file nghi ngờ ransomware!\n"
                    "Xem tab ⚠️ RANSOMWARE để biết chi tiết.")

        elif kind == "STOPPED":
            _, done, total = item
            # Still build report with whatever we have
            safe_c   = sum(1 for r in self._rows if r["status"] == "SAFE")
            ransom_c = len(self._rows) - safe_c
            self._notebook.tab(0, text=f"📋  ALL FILES ({len(self._rows)})")
            self._notebook.tab(1, text=f"⚠️  RANSOMWARE ({ransom_c})")
            self._notebook.tab(2, text=f"✅  SAFE ({safe_c})")
            self._draw_entropy_report()
            self._draw_crypto_report()
            self._lbl_status.configure(
                text=f"Scan stopped at {done}/{total} files.", text_color=ACCENT_YLW)

    def _make_row_values(self, row: dict, idx: int) -> tuple:
        return (
            idx, row["name"], row["path"],
            _fmt_size(row["size"]),
            f'{row["entropy"]:.4f}',
            f'{row["h_ratio"]:.1%}',
            f'{row["prob"]:.1%}',
            row.get("crypto", "?"),
            row["magic"],
            row["status"],
        )

    def _insert_row_to(self, tv: ttk.Treeview, row: dict, idx: int):
        """Insert a result row into a specific treeview."""
        is_ransom = row["status"] == "RANSOMWARE"
        tag = "ransom" if is_ransom else ("safe" if idx % 2 == 0 else "safe_alt")
        tv.insert("", "end", values=self._make_row_values(row, idx), tags=(tag,))
        tv.yview_moveto(1)

    def _insert_row(self, row: dict, idx: int):
        """Legacy: insert into ALL tab only (used by search refresh)."""
        search = self._search_var.get().lower()
        if search and search not in row["name"].lower() \
                  and search not in row["path"].lower() \
                  and search not in row["status"].lower():
            return
        self._insert_row_to(self._table, row, idx)

    def _update_stats(self):
        total    = len(self._rows)
        safe_c   = sum(1 for r in self._rows if r["status"] == "SAFE")
        ransom_c = total - safe_c
        avg_h    = sum(r["entropy"] for r in self._rows) / max(total, 1)
        self._stat_vars["total"].set(str(total))
        self._stat_vars["safe"].set(str(safe_c))
        self._stat_vars["ransom"].set(str(ransom_c))
        self._stat_vars["avg_h"].set(f"{avg_h:.3f}")

    # ── Search / filter ───────────────────────────────────────────────────────

    def _on_search(self, *_):
        query = self._search_var.get().lower()
        # Refresh ALL tab with filter
        self._table.delete(*self._table.get_children())
        ri = rj = 0
        for row in self._rows:
            match = (not query
                     or query in row["name"].lower()
                     or query in row["path"].lower()
                     or query in row["status"].lower())
            if match:
                ri += 1
                self._insert_row_to(self._table, row, ri)

    # ── Sorting ───────────────────────────────────────────────────────────────

    def _sort_treeview(self, tv: ttk.Treeview, col: str):
        """Sort self._rows and refresh all 3 treeviews."""
        num_cols = {"entropy", "h_ratio", "prob", "size"}
        try:
            self._rows.sort(
                key=lambda r: r.get(col, 0) if col in num_cols else str(r.get(col, "")),
                reverse=(col in num_cols))
        except Exception:
            self._rows.sort(key=lambda r: str(r.get(col, "")))
        self._refresh_all_tabs()

    def _sort_by(self, col: str):
        self._sort_treeview(self._table, col)

    def _refresh_all_tabs(self):
        """Repopulate all 3 treeviews from self._rows."""
        for tv in (self._table, self._tbl_ransom, self._tbl_safe):
            tv.delete(*tv.get_children())
        ai = ri = si = 0
        for row in self._rows:
            ai += 1
            self._insert_row_to(self._table, row, ai)
            if row["status"] == "RANSOMWARE":
                ri += 1
                self._insert_row_to(self._tbl_ransom, row, ri)
            else:
                si += 1
                self._insert_row_to(self._tbl_safe, row, si)

    # ── Row detail popup ──────────────────────────────────────────────────────

    @staticmethod
    def _crypto_forensics_detail_text(row: dict) -> str:
        """Text đầy đủ cho panel CRYPTO FORENSICS trong popup chi tiết."""
        lines: list[str] = []
        fu = row.get("crypto_fusion") or {}
        if fu:
            lines.append("══ FUSION — đa tầng (heuristic + crypto-family ML + temporal + I/O) ══")
            lines.append(f"  Kết luận: {row.get('crypto_fused_display', fu.get('fused_display', '?'))}")
            abst = row.get("crypto_abstain", fu.get('abstain'))
            lines.append(f"  abstain: {abst}  │  ML source: {row.get('crypto_ml_src', fu.get('ml_source', '?'))}")
            ar = fu.get("abstain_reasons") or []
            if ar:
                lines.append(f"  lý do abstain: {', '.join(ar)}")
            probs = fu.get("fused_probs") or row.get("crypto_family_probs") or {}
            if probs:
                top = sorted(probs.items(), key=lambda kv: -float(kv[1]))[:6]
                lines.append("  xác suất fused: "
                             + ", ".join(f"{k}={float(v):.2f}" for k, v in top))
            w = fu.get("weights") or {}
            if w:
                lines.append(
                    f"  weights w_h/w_ml/w_t/w_p: "
                    f"{float(w.get('heuristic',0)):.2f}/{float(w.get('ml',0)):.2f}/"
                    f"{float(w.get('temporal',0)):.2f}/{float(w.get('process',0)):.2f}"
                )
            inp = fu.get("inputs") or {}
            lines.append(f"  temporal_score: {float(inp.get('temporal_score', 0)):.3f}")
            td = inp.get("temporal_detail") or {}
            if isinstance(td, dict) and td:
                lines.append(
                    f"    … events≈{td.get('events', 0)}, rate/min≈{td.get('rate_per_min', 0):.1f}, "
                    f"H≥7.45_frac≈{td.get('high_h_frac', 0):.2f}"
                )
            pn = inp.get("process_note") or ""
            lines.append(f"  process_pressure: {float(inp.get('process_pressure', 0)):.3f}  │  {pn}")
            lines.append("")
            pv = fu.get("prior_vec") or {}
            mv = fu.get("ml_vec") or {}
            if pv:
                lines.append("PRIOR (heuristic → 4 family)")
                top = sorted(pv.items(), key=lambda kv: -float(kv[1]))[:6]
                lines.append(
                    "  " + ", ".join(f"{k}={float(v):.3f}" for k, v in top)
                )
                lines.append("")
            if mv:
                lines.append("ML-only probabilities (crypto-family classifier)")
                top = sorted(mv.items(), key=lambda kv: -float(kv[1]))[:6]
                lines.append(
                    "  " + ", ".join(f"{k}={float(v):.3f}" for k, v in top)
                )
                lines.append("")

        cands = row.get("crypto_candidates") or {}
        if isinstance(cands, dict) and cands:
            lines.append("ỨNG VIÊN (điểm heuristic — càng cao càng khớp)")
            for k, v in sorted(cands.items(), key=lambda kv: -float(kv[1]))[:14]:
                try:
                    lines.append(f"  • {k}: {float(v):.2f}")
                except (TypeError, ValueError):
                    lines.append(f"  • {k}: {v}")
            lines.append("")
        signals = row.get("crypto_signals") or {}
        if isinstance(signals, dict) and signals:
            lines.append("TÍN HIỆU THỐNG KÊ (snapshot phân tích)")
            for k, v in list(signals.items())[:18]:
                lines.append(f"  • {k}: {v}")
            lines.append("")
        lines.append("BẰNG CHỨNG / GHI CHÚ")
        ev = row.get("crypto_evidence") or []
        if ev:
            for ev_item in ev[:20]:
                lines.append(f"  • {ev_item}")
        else:
            lines.append("  • (Không có chi tiết bổ sung)")
        return "\n".join(lines)

    _FAMILY_LABEL_VI = {
        "not_encrypted": "plaintext hoặc không giống ciphertext mạnh",
        "aes_like": "giống mã khối kiểu AES",
        "stream_like": "giống stream hoặc ChaCha / CTR",
        "xor_like": "giống XOR hoặc lớp mỏng",
    }

    def _detail_verdict_card(
        self,
        parent,
        row: dict,
        fu0: dict,
    ) -> None:
        """Khối kết luận đọc được: phán quyết chính + vì sao (không thay thế tab chi tiết)."""
        is_ransom = row.get("status") == "RANSOMWARE"
        prob = float(row.get("prob", 0.0))
        ent = float(row.get("entropy", 0.0))
        hr = float(row.get("h_ratio", 0.0))

        card_bg = "#1a0f14" if is_ransom else "#0c1a14"
        edge = ACCENT_RED if is_ransom else ACCENT_GRN
        card = ctk.CTkFrame(
            parent, fg_color=card_bg, corner_radius=10,
            border_width=1, border_color=edge,
        )
        card.pack(fill="x", padx=4, pady=(2, 14))
        inner = ctk.CTkFrame(card, fg_color="transparent")
        inner.pack(fill="x", padx=16, pady=14)

        ctk.CTkLabel(
            inner, text="KẾT LUẬN",
            font=("Segoe UI", 10, "bold"),
            text_color=TEXT_DIM,
            anchor="w",
        ).pack(anchor="w")
        headline = (
            "File được xếp vào nhóm RANSOMWARE"
            if is_ransom
            else "File được đánh giá an toàn, không gán nhãn ransomware"
        )
        ctk.CTkLabel(
            inner,
            text=headline,
            font=("Segoe UI Semibold", 17, "bold"),
            text_color=edge,
            anchor="w",
        ).pack(anchor="w", pady=(2, 10))

        lines: list[str] = []
        if is_ransom:
            lines.append(
                f"Mô hình Random Forest ước lượng xác suất ransomware là {prob:.1%}. "
                "Giá trị càng cao thì càng giống các mẫu ransomware trong dữ liệu huấn luyện."
            )
        else:
            lines.append(
                f"Mô hình Random Forest cho xác suất ransomware {prob:.1%} — "
                "mô hình không gán nhãn ransomware cho file này."
            )

        if ent >= 7.85:
            lines.append(
                f"Entropy Shannon ~{ent:.2f}/8; khối entropy rất cao chiếm ~{hr:.0%}. "
                "Dữ liệu trông rất ngẫu nhiên, thường thấy ở nội dung đã mã hóa hoặc nén mạnh."
            )
        else:
            lines.append(
                f"Entropy ~{ent:.2f}/8; tỷ lệ khối có entropy rất cao: {hr:.0%}."
            )

        cr = str(row.get("crypto_risk") or "UNKNOWN")
        cd = str(row.get("crypto") or "")
        if is_ransom and cd and cd not in ("?", "NOT_ENCRYPTED"):
            lines.append(
                f"Heuristic crypto — chỉ tham khảo, không phải giải mã: “{cd}”, mức rủi ro {cr}."
            )

        ev = row.get("crypto_evidence") or []
        if is_ransom and ev:
            snippet = str(ev[0]).strip()
            if len(snippet) > 200:
                snippet = snippet[:200] + "…"
            lines.append(f"Bằng chứng/bối cảnh: {snippet}")

        abstain = bool(row.get("crypto_abstain", fu0.get("abstain")))
        fused = str(row.get("crypto_fused_display", fu0.get("fused_display", "")))
        if fused and fused not in ("—", "?", ""):
            if abstain:
                lines.append(
                    f"Gợi ý nhóm mã sau fusion: “{fused}”. "
                    "Hệ thống đánh giá chưa đủ chắc để khẳng định một nhóm hẹp — xem tab Fusion."
                )
            else:
                lines.append(
                    f"Gợi ý nhóm mã sau fusion: “{fused}”. "
                    "Đây chỉ là phân loại thống kê thô, không chứng minh thuật toán cụ thể."
                )

        for para in lines:
            ctk.CTkLabel(
                inner,
                text=para,
                font=("Segoe UI", 11),
                text_color=TEXT_PRI,
                anchor="w",
                justify="left",
                wraplength=920,
            ).pack(anchor="w", pady=(0, 8))

        ctk.CTkLabel(
            inner,
            text=(
                "Ghi chú: công cụ hỗ trợ. Ba tab đầu · Tóm tắt, Fusion, Heuristic · cho chi tiết từng lớp. "
                "Khối này gói phán quyệt chung; bên dưới là báo cáo đầy đủ và JSON fusion."
            ),
            font=("Segoe UI", 9),
            text_color=TEXT_DIM,
            anchor="w",
            justify="left",
            wraplength=920,
        ).pack(anchor="w", pady=(4, 0))

    def _detail_mk_scroll_tab(self, tab) -> ctk.CTkScrollableFrame:
        sf = ctk.CTkScrollableFrame(
            tab,
            fg_color="#0d1526",
            corner_radius=8,
            border_width=1,
            border_color=BORDER_HL,
        )
        sf.pack(fill="both", expand=True, padx=8, pady=8)
        return sf

    def _detail_section_title(self, parent, text: str) -> None:
        ctk.CTkLabel(
            parent,
            text=text,
            fg_color="transparent",
            text_color=ACCENT_CYAN,
            font=("Segoe UI", 12, "bold"),
            anchor="w",
        ).pack(fill="x", padx=6, pady=(14, 6))

    def _detail_kv_row(self, parent, label: str, value: str, *,
                       value_color: str | None = None, wraplength: int = 0) -> None:
        vf = value_color if value_color is not None else TEXT_PRI
        wrap = wraplength if wraplength > 0 else 720
        line = ctk.CTkFrame(parent, fg_color="transparent")
        line.pack(fill="x", padx=6, pady=4)
        ctk.CTkLabel(
            line,
            text=f"{label}:",
            fg_color="transparent",
            text_color=TEXT_SEC,
            font=("Segoe UI", 11, "bold"),
            width=150,
            anchor="nw",
        ).pack(side="left", anchor="nw", pady=0)
        ctk.CTkLabel(
            line,
            text=value,
            fg_color="transparent",
            text_color=vf,
            font=("Consolas", 11),
            anchor="nw",
            justify="left",
            wraplength=wrap,
        ).pack(side="left", fill="x", expand=True, padx=(8, 0))

    def _detail_prob_rows(
        self,
        parent,
        probs: dict | None,
        *,
        pretty: dict[str, str] | None = None,
        palette: list[str] | None = None,
    ) -> None:
        if not probs:
            ctk.CTkLabel(
                parent,
                text="Không có",
                fg_color="transparent",
                text_color=TEXT_DIM,
                font=("Segoe UI", 10),
            ).pack(anchor="w", padx=8)
            return
        pal = palette or [ACCENT_CYAN, ACCENT_YLW, ACCENT_BLUE, ACCENT_GRN]
        pr = pretty or {}
        for idx, (k, v) in enumerate(
                sorted(probs.items(), key=lambda kv: -float(kv[1]))):
            try:
                pval = float(v)
            except (TypeError, ValueError):
                pval = 0.0
            pval = max(0.0, min(1.0, pval))
            title = pr.get(k, k.replace("_", " "))
            band = ctk.CTkFrame(parent, fg_color="#111b31", corner_radius=6)
            band.pack(fill="x", padx=6, pady=5)
            rowf = ctk.CTkFrame(band, fg_color="transparent")
            rowf.pack(fill="x", padx=10, pady=8)
            ctk.CTkLabel(
                rowf,
                text=title[:56],
                fg_color="transparent",
                text_color=TEXT_PRI,
                font=("Segoe UI", 11, "bold"),
                width=278,
                anchor="w",
            ).pack(side="left")
            pb = ctk.CTkProgressBar(
                rowf,
                height=15,
                fg_color="#1b2743",
                progress_color=pal[idx % len(pal)],
            )
            pb.pack(side="left", fill="x", expand=True, padx=(10, 10))
            pb.set(pval)
            ctk.CTkLabel(
                rowf,
                text=f"{pval:.1%}",
                fg_color="transparent",
                text_color=TEXT_SEC,
                font=("Consolas", 11, "bold"),
                width=54,
                anchor="e",
            ).pack(side="left")

    def _on_row_detail(self, event):
        widget = event.widget
        sel = widget.selection()
        if not sel:
            return
        vals = widget.item(sel[0], "values")
        if not vals:
            return
        name_v, path_v = vals[1], vals[2]
        row = next((r for r in self._rows
                    if r["name"] == name_v and r["path"] == path_v), None)
        if not row:
            return
        self._show_analysis_detail_dialog(row)

    def _show_analysis_detail_dialog(self, row: dict):
        """Cửa sổ chi tiết: Tabview + vùng cuộn, thanh xác suất, JSON."""
        is_ransom = row["status"] == "RANSOMWARE"
        status_col = ACCENT_RED if is_ransom else ACCENT_GRN
        status_bg = "#2a1017" if is_ransom else "#0f2318"

        win = ctk.CTkToplevel(self, fg_color=BG_MID)
        win.title(f"Chi tiết phân tích — {row['name']}")
        win.geometry("1040x760")
        win.minsize(940, 640)
        win.resizable(True, True)
        win.transient(self)
        win.grab_set()

        header = ctk.CTkFrame(win, fg_color="#0f192d", height=90, corner_radius=0)
        header.pack(fill="x")
        header.pack_propagate(False)
        hdr_left = ctk.CTkFrame(header, fg_color="#0f192d")
        hdr_left.pack(side="left", fill="both", expand=True, padx=(14, 8), pady=10)
        ctk.CTkLabel(
            hdr_left,
            text=row["name"],
            fg_color="#0f192d",
            text_color=TEXT_PRI,
            font=("Segoe UI Semibold", 16, "bold"),
            anchor="w",
        ).pack(anchor="w")
        full_fp = str(Path(row["path"]) / row["name"])
        ctk.CTkLabel(
            hdr_left,
            text=full_fp,
            fg_color="#0f192d",
            text_color=TEXT_DIM,
            font=("Consolas", 10),
            anchor="w",
            wraplength=760,
            justify="left",
        ).pack(anchor="w", pady=(4, 0))
        ctk.CTkLabel(
            header,
            text=row["status"],
            fg_color=status_bg,
            text_color=status_col,
            corner_radius=14,
            font=("Segoe UI", 12, "bold"),
            width=150,
        ).pack(side="right", padx=16, pady=20, ipady=6)

        body = ctk.CTkFrame(win, fg_color=BG_MID)
        body.pack(fill="both", expand=True, padx=14, pady=(8, 6))

        cards = ctk.CTkFrame(body, fg_color=BG_MID)
        cards.pack(fill="x")
        card_specs = [
            ("Entropy tối đa 8 bit", f'{row["entropy"]:.4f} / 8.0', ACCENT_YLW),
            ("Tỷ lệ khối entropy cao", f'{row["h_ratio"]:.2%}', ACCENT_CYAN),
            ("Xác suất ransomware RF", f'{row["prob"]:.2%}', ACCENT_BLUE),
            ("Kích thước file", _fmt_size(row["size"]), TEXT_PRI),
        ]
        for title, value, col in card_specs:
            card = ctk.CTkFrame(cards, fg_color="#162643", border_width=1,
                                border_color=BORDER_HL)
            card.pack(side="left", fill="x", expand=True, padx=4, pady=2)
            ctk.CTkLabel(
                card, text=title, fg_color="#162643", text_color=TEXT_DIM,
                font=("Segoe UI", 10, "bold"),
            ).pack(anchor="w", padx=10, pady=(8, 1))
            ctk.CTkLabel(
                card, text=value, fg_color="#162643", text_color=col,
                font=("Segoe UI Semibold", 15, "bold"),
            ).pack(anchor="w", padx=10, pady=(0, 8))

        tabs = ctk.CTkTabview(
            body, fg_color=BG_MID,
            segmented_button_fg_color="#162643",
            segmented_button_selected_color="#1f4f9b",
        )
        tabs.pack(fill="both", expand=True, pady=(10, 0))

        # Tab labels phải ngắn để không bị tràn/ẩn trên màn hình nhỏ.
        t_sum = tabs.add("Tóm tắt")
        t_fus = tabs.add("Fusion")
        t_heu = tabs.add("Heuristic")
        t_raw = tabs.add("Kết luận")

        fu0 = row.get("crypto_fusion") or {}

        sf_sum = self._detail_mk_scroll_tab(t_sum)

        self._detail_section_title(sf_sum, "Đường dẫn file")
        self._detail_kv_row(sf_sum, "Full path", full_fp, wraplength=860)

        self._detail_section_title(
            sf_sum,
            "Random Forest · so với mẫu ransomware đã học",
        )
        rf_line = ctk.CTkFrame(sf_sum, fg_color="transparent")
        rf_line.pack(fill="x", padx=8, pady=6)
        ctk.CTkLabel(
            rf_line, text="Xác suất ransomware",
            fg_color="transparent", text_color=TEXT_SEC,
            font=("Segoe UI", 11, "bold"), width=170, anchor="w",
        ).pack(side="left")
        prb = ctk.CTkProgressBar(
            rf_line, height=16, fg_color="#1b2743", progress_color=ACCENT_BLUE)
        prb.pack(side="left", fill="x", expand=True, padx=(8, 12))
        prb.set(max(0.0, min(1.0, float(row.get("prob", 0.0)))))
        ctk.CTkLabel(
            rf_line, text=f'{float(row.get("prob", 0.0)):.1%}',
            fg_color="transparent", text_color=TEXT_PRI,
            font=("Consolas", 12, "bold"), width=56, anchor="e",
        ).pack(side="left")

        self._detail_section_title(sf_sum, "Entropy Shannon · mức ngẫu nhiên của byte")
        en_line = ctk.CTkFrame(sf_sum, fg_color="transparent")
        en_line.pack(fill="x", padx=8, pady=6)
        ctk.CTkLabel(
            en_line, text="H / 8 bit",
            fg_color="transparent", text_color=TEXT_SEC,
            font=("Segoe UI", 11, "bold"), width=170, anchor="w",
        ).pack(side="left")
        enb = ctk.CTkProgressBar(
            en_line, height=16, fg_color="#1b2743", progress_color=ACCENT_YLW)
        enb.pack(side="left", fill="x", expand=True, padx=(8, 12))
        enb.set(max(0.0, min(1.0, float(row["entropy"]) / 8.0)))
        ctk.CTkLabel(
            en_line, text=f'{float(row["entropy"]):.3f}/8',
            fg_color="transparent", text_color=TEXT_PRI,
            font=("Consolas", 12, "bold"), width=72, anchor="e",
        ).pack(side="left")
        ctk.CTkLabel(
            sf_sum,
            text=_entropy_bar(row["entropy"], 36),
            fg_color="transparent",
            text_color=TEXT_DIM,
            font=("Consolas", 10),
            anchor="w",
        ).pack(anchor="w", padx=14, pady=(0, 8))

        self._detail_section_title(sf_sum, "Metadata")
        self._detail_kv_row(sf_sum, "Thư mục", row["path"], wraplength=860)
        self._detail_kv_row(sf_sum, "Định dạng file", str(row.get("magic", "—")))
        self._detail_kv_row(
            sf_sum, "Trạng thái AI", row["status"], value_color=status_col)

        self._detail_section_title(sf_sum, "Gợi ý nhóm mã từ fusion · thống kê, không giải mã")
        self._detail_kv_row(
            sf_sum, "Nhãn gợi ý",
            str(row.get("crypto_fused_display", fu0.get("fused_display", "—"))),
            value_color=ACCENT_CYAN)
        _abst = row.get("crypto_abstain", fu0.get("abstain"))
        self._detail_kv_row(
            sf_sum, "Tạm không gán nhãn chi tiết",
            "Có · xem thêm tab Fusion" if _abst else "Không",
        )
        self._detail_kv_row(
            sf_sum, "Nguồn mô hình crypto-family",
            str(row.get("crypto_ml_src", fu0.get("ml_source", "—"))))

        sf_f = self._detail_mk_scroll_tab(t_fus)
        ctk.CTkLabel(
            sf_f,
            text=(
                "Fusion gộp heuristic ban đầu, xác suất từ mô hình ML nếu có, và tín hiệu hành vi cùng ghi đĩa. "
                "Các phần trăm cho biết kiểu nào gần nhất theo thống kê byte, không khẳng định đúng thuật toán."
            ),
            fg_color="transparent",
            text_color=TEXT_SEC,
            font=("Segoe UI", 10),
            anchor="w",
            justify="left",
            wraplength=930,
        ).pack(anchor="w", padx=10, pady=(6, 4))
        fd = str(row.get("crypto_fused_display", fu0.get("fused_display", "—")))
        ctk.CTkLabel(
            sf_f, text=f"Gợi ý sau fusion: {fd}",
            fg_color="transparent",
            text_color=ACCENT_CYAN,
            font=("Segoe UI Semibold", 15, "bold"),
            anchor="w", wraplength=920, justify="left",
        ).pack(anchor="w", padx=10, pady=(4, 8))
        is_abs = bool(row.get("crypto_abstain", fu0.get("abstain")))
        badge_txt = (
            "CHƯA ĐỦ CHẮC · NÊN XEM KỸ"
            if is_abs
            else "ĐỦ TIN CẬY ĐỂ GÁN NHÃN GỢI Ý"
        )
        ctk.CTkLabel(
            sf_f, text=badge_txt,
            fg_color="#2a2210" if is_abs else "#0f2318",
            text_color=ACCENT_YLW if is_abs else ACCENT_GRN,
            corner_radius=8, font=("Segoe UI", 11, "bold"),
        ).pack(anchor="w", padx=10, pady=(0, 12), ipadx=10, ipady=6)
        ar = fu0.get("abstain_reasons") or []
        if ar:
            self._detail_kv_row(
                sf_f, "Lý do từ chối nhãn", ", ".join(str(x) for x in ar))

        self._detail_section_title(sf_f, "Xác suất sau fusion · 4 nhóm")
        fused_p = fu0.get("fused_probs") or row.get("crypto_family_probs") or {}
        self._detail_prob_rows(sf_f, fused_p, pretty=self._FAMILY_LABEL_VI)

        pri, mlv = fu0.get("prior_vec"), fu0.get("ml_vec")
        if pri:
            self._detail_section_title(sf_f, "Heuristic trước khi trộn · 4 nhóm")
            self._detail_prob_rows(sf_f, pri, pretty=self._FAMILY_LABEL_VI)
        if mlv:
            self._detail_section_title(sf_f, "Riêng mô hình ML · nhóm crypto")
            self._detail_prob_rows(sf_f, mlv, pretty=self._FAMILY_LABEL_VI)

        self._detail_section_title(sf_f, "Trọng số fusion")
        wv = fu0.get("weights") or {}
        if wv:
            self._detail_kv_row(
                sf_f, "Tỷ trọng từng phần",
                f'{float(wv.get("heuristic", 0)):.2f} / {float(wv.get("ml", 0)):.2f} / '
                f'{float(wv.get("temporal", 0)):.2f} / {float(wv.get("process", 0)):.2f}')
        inp = fu0.get("inputs") or {}
        self._detail_section_title(sf_f, "Biến động theo thời gian")
        self._detail_kv_row(
            sf_f, "Điểm biến động",
            f'{float(inp.get("temporal_score", 0)):.4f}')
        td = inp.get("temporal_detail") or {}
        if isinstance(td, dict) and td:
            inner = ctk.CTkFrame(sf_f, fg_color="#111b31", corner_radius=6)
            inner.pack(fill="x", padx=12, pady=4)
            for k, v in sorted(td.items(), key=lambda x: str(x[0])):
                try:
                    vs = f"{float(v):.4f}"
                except (TypeError, ValueError):
                    vs = str(v)
                r2 = ctk.CTkFrame(inner, fg_color="transparent")
                r2.pack(fill="x", padx=10, pady=2)
                ctk.CTkLabel(r2, text=str(k), width=200, anchor="w",
                             text_color=TEXT_SEC, font=("Segoe UI", 10, "bold"),
                             fg_color="transparent").pack(side="left")
                ctk.CTkLabel(r2, text=vs, anchor="w", text_color=TEXT_PRI,
                             font=("Consolas", 10), fg_color="transparent").pack(
                                 side="left", fill="x", expand=True)

        self._detail_section_title(sf_f, "Áp lực ghi đĩa tổng")
        self._detail_kv_row(
            sf_f, "Áp lực tiến trình",
            f'{float(inp.get("process_pressure", 0)):.4f}')
        self._detail_kv_row(
            sf_f, "Ghi chú",
            str(inp.get("process_note", "—")), wraplength=860)

        sf_h = self._detail_mk_scroll_tab(t_heu)
        ctk.CTkLabel(
            sf_h,
            text=(
                "Heuristic đối chiếu mẫu byte và chữ ký đã biết, ví dụ WannaCry, cùng điểm ứng viên thuật toán. "
                "Dòng in đậm là heuristic tầng 1. Phán quyết tổng hợp với RF và entropy nằm ở tab cuối."
            ),
            fg_color="transparent",
            text_color=TEXT_SEC,
            font=("Segoe UI", 10),
            anchor="w",
            justify="left",
            wraplength=930,
        ).pack(anchor="w", padx=10, pady=(6, 8))
        crypto_disp = row.get("crypto", "?")
        crypto_conf = float(row.get("crypto_conf", 0.0))
        crypto_risk = row.get("crypto_risk", "UNKNOWN")
        risk_colors = {
            "LOW": ACCENT_GRN, "MEDIUM": ACCENT_YLW, "HIGH": "#ff9f43",
            "CRITICAL": ACCENT_RED, "UNKNOWN": TEXT_SEC,
        }
        risk_col = risk_colors.get(crypto_risk, TEXT_SEC)
        self._detail_section_title(sf_h, "Heuristic tầng 1")
        ctk.CTkLabel(
            sf_h, text=crypto_disp, fg_color="transparent",
            text_color=risk_col, font=("Segoe UI Semibold", 16, "bold"),
            anchor="w",
        ).pack(anchor="w", padx=10, pady=(0, 4))
        self._detail_kv_row(sf_h, "Mã thuật toán nội bộ", str(row.get("crypto_algo", "—")))
        self._detail_kv_row(sf_h, "Mức rủi ro", str(crypto_risk), value_color=risk_col)
        heu_line = ctk.CTkFrame(sf_h, fg_color="transparent")
        heu_line.pack(fill="x", padx=8, pady=6)
        ctk.CTkLabel(
            heu_line, text="Độ tin heuristic",
            fg_color="transparent", text_color=TEXT_SEC,
            font=("Segoe UI", 11, "bold"), width=170, anchor="w",
        ).pack(side="left")
        cm = ctk.CTkProgressBar(
            heu_line, height=14, fg_color="#1b2743", progress_color=risk_col)
        cm.pack(side="left", fill="x", expand=True, padx=(8, 12))
        cm.set(max(0.0, min(1.0, crypto_conf)))
        ctk.CTkLabel(
            heu_line, text=f"{crypto_conf:.0%}",
            fg_color="transparent", text_color=TEXT_PRI,
            font=("Consolas", 11, "bold"), width=48, anchor="e",
        ).pack(side="left")

        self._detail_section_title(sf_h, "Điểm ứng viên thuật toán")
        cand = row.get("crypto_candidates") or {}
        self._detail_prob_rows(sf_h, cand if cand else None)

        self._detail_section_title(sf_h, "Tín hiệu thống kê")
        sig = row.get("crypto_signals") or {}
        if sig:
            box = ctk.CTkFrame(sf_h, fg_color="#111b31", corner_radius=6)
            box.pack(fill="x", padx=10, pady=4)
            for k, v in list(sig.items())[:64]:
                r3 = ctk.CTkFrame(box, fg_color="transparent")
                r3.pack(fill="x", padx=10, pady=3)
                ctk.CTkLabel(
                    r3, text=str(k), width=230, anchor="nw",
                    text_color=TEXT_SEC, font=("Segoe UI", 10, "bold"),
                    fg_color="transparent").pack(side="left", anchor="nw")
                ctk.CTkLabel(
                    r3, text=str(v), anchor="nw",
                    text_color=TEXT_PRI, wraplength=640, justify="left",
                    font=("Consolas", 10), fg_color="transparent").pack(
                        side="left", fill="x", expand=True, padx=(8, 0))
        else:
            ctk.CTkLabel(
                sf_h, text="Không có",
                fg_color="transparent",
                text_color=TEXT_DIM, font=("Segoe UI", 10),
            ).pack(anchor="w", padx=8)

        self._detail_section_title(sf_h, "Bằng chứng")
        ev_frame = ctk.CTkFrame(
            sf_h, fg_color="#172441", corner_radius=6,
            border_width=1, border_color=BORDER_HL)
        ev_frame.pack(fill="x", padx=10, pady=(4, 12))
        ev_box = ctk.CTkTextbox(
            ev_frame, height=240, fg_color="#172441", border_width=0,
            text_color=TEXT_PRI, font=("Consolas", 10))
        ev_box.pack(fill="x", padx=8, pady=8)
        ev_lines = row.get("crypto_evidence") or []
        ev_box.insert(
            "1.0",
            "\n".join(f"• {e}" for e in ev_lines) if ev_lines else "Không có")
        ev_box.configure(state="disabled")

        raw_fr = ctk.CTkFrame(t_raw, fg_color=BG_MID)
        raw_fr.pack(fill="both", expand=True, padx=8, pady=8)
        self._detail_section_title(raw_fr, "Kết luận thuật toán tổng hợp")
        self._detail_verdict_card(raw_fr, row, fu0)
        ctk.CTkLabel(
            raw_fr, text="Báo cáo văn bản đầy đủ",
            fg_color="transparent", text_color=ACCENT_CYAN,
            font=("Segoe UI", 12, "bold"),
        ).pack(anchor="w", pady=(0, 6))
        tb1 = ctk.CTkTextbox(
            raw_fr, height=280, fg_color="#172441", border_color=BORDER_HL,
            border_width=1, text_color=TEXT_PRI, font=("Consolas", 10))
        tb1.pack(fill="both", expand=True, pady=(0, 10))
        tb1.insert("1.0", self._crypto_forensics_detail_text(row))
        tb1.configure(state="disabled")

        ctk.CTkLabel(
            raw_fr, text="Fusion dạng JSON · có thể bị cắt ngắn",
            fg_color="transparent", text_color=ACCENT_CYAN,
            font=("Segoe UI", 12, "bold"),
        ).pack(anchor="w", pady=(4, 6))
        tb2 = ctk.CTkTextbox(
            raw_fr, height=220, fg_color="#172441", border_color=BORDER_HL,
            border_width=1, text_color=TEXT_PRI, font=("Consolas", 9))
        tb2.pack(fill="both", expand=True)
        try:
            blob = json.dumps(fu0, indent=2, ensure_ascii=False)
            if len(blob) > 16000:
                blob = blob[:16000] + "\n... [truncated]"
            tb2.insert("1.0", blob or "{}")
        except Exception as exc:
            tb2.insert("1.0", f"Lỗi JSON:\n{exc}")
        tb2.configure(state="disabled")

        footer = ctk.CTkFrame(win, fg_color=BG_MID)
        footer.pack(fill="x", padx=14, pady=(4, 12))
        ctk.CTkLabel(
            footer,
            text="Double-click một dòng trong bảng để mở lại cửa sổ này.",
            fg_color="transparent", text_color=TEXT_DIM,
            font=("Segoe UI", 10),
        ).pack(side="left", padx=4)
        ctk.CTkButton(
            footer, text="Đóng",
            fg_color="#1f4f9b", hover_color="#2b62bd",
            text_color="white", cursor='hand2',
            command=win.destroy,
        ).pack(side="right", ipadx=24, ipady=8)

    def _export_png(self):
        if not self._rows:
            messagebox.showinfo("Chưa có dữ liệu", "Hãy quét ít nhất 1 file trước.")
            return
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        default_name = f"scan_report_{ts}.png"
        save_path = filedialog.asksaveasfilename(
            title="Lưu báo cáo PNG",
            defaultextension=".png",
            initialfile=default_name,
            filetypes=[("PNG Image", "*.png"), ("All files", "*.*")])
        if not save_path:
            return

        self._lbl_status.configure(text="⏳ Exporting PNG...", text_color=ACCENT_YLW)
        self.update_idletasks()

        def _do_export():
            try:
                export_report_png(self._rows, self._scan_dir, save_path)
                self.after(0, lambda: (
                    self._lbl_status.configure(
                        text=f"✅ Exported: {Path(save_path).name}", text_color=ACCENT_GRN),
                    messagebox.showinfo("Xuất thành công",
                                        f"Đã lưu báo cáo PNG:\n{save_path}")
                ))
            except Exception as e:
                self.after(0, lambda: (
                    self._lbl_status.configure(text=f"❌ Export failed: {e}", text_color=ACCENT_RED),
                    messagebox.showerror("Lỗi", str(e))
                ))
        threading.Thread(target=_do_export, daemon=True).start()

    def _export_csv(self):
        if not self._rows:
            messagebox.showinfo("Chưa có dữ liệu", "Hãy quét ít nhất 1 file trước.")
            return
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        save_path = filedialog.asksaveasfilename(
            title="Lưu CSV",
            defaultextension=".csv",
            initialfile=f"scan_report_{ts}.csv",
            filetypes=[("CSV", "*.csv")])
        if not save_path:
            return
        try:
            import csv
            with open(save_path, "w", newline="", encoding="utf-8") as f:
                # NOTE: mỗi row có thể chứa thêm nhiều field forensics/crypto.
                # Export CSV mặc định chỉ lấy các cột chính và bỏ qua field dư.
                writer = csv.DictWriter(
                    f,
                    fieldnames=[
                        "name", "path", "size", "entropy",
                        "h_ratio", "prob", "magic", "status",
                        # Cipher / crypto-forensics (hiển thị giống cột Cipher 🔐)
                        "crypto", "crypto_algo", "crypto_conf", "crypto_risk",
                        "crypto_fused_display", "crypto_abstain", "crypto_ml_src",
                    ],
                    extrasaction="ignore",
                )
                writer.writeheader()
                writer.writerows(self._rows)
            self._lbl_status.configure(
                text=f"✅ CSV saved: {Path(save_path).name}", text_color=ACCENT_GRN)
        except Exception as e:
            messagebox.showerror("Lỗi", str(e))

    # ── Cleanup ───────────────────────────────────────────────────────────────

    def _on_close(self):
        self._stop_evt.set()
        self.destroy()


# ─────────────────────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

