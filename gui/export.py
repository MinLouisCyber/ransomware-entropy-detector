"""
gui/export.py
=============
Export báo cáo quét ra các định dạng khác nhau.

Hàm công khai:
  - export_report_png(rows, scan_dir, save_path) → str
      Xuất báo cáo quét toàn bộ thành file PNG đẹp dùng matplotlib.
"""

import csv
from datetime import datetime
from collections import Counter

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

from gui.theme import ACCENT_BLUE, ACCENT_GRN, ACCENT_RED, ACCENT_YLW, TEXT_DIM, _fmt_size


# ─────────────────────────────────────────────────────────────────────────────
# PNG export
# ─────────────────────────────────────────────────────────────────────────────

def export_report_png(rows: list[dict], scan_dir: str, save_path: str) -> str:
    """
    Xuất báo cáo quét toàn bộ thành file PNG đẹp dùng matplotlib.

    Layout:
      Row 0: Header banner (tên tool, thư mục, thời gian)
      Row 1: 4 stat cards (TOTAL, SAFE, RANSOMWARE, AVG ENTROPY)
      Row 2: Bảng chi tiết từng file

    Args:
        rows      : Danh sách dict kết quả từ scan worker.
        scan_dir  : Thư mục đã quét.
        save_path : Đường dẫn file PNG đầu ra.
    Returns:
        str: save_path nếu thành công.
    """
    total     = len(rows)
    safe_c    = sum(1 for r in rows if r["status"] == "SAFE")
    ransom_c  = total - safe_c
    avg_h     = sum(r["entropy"] for r in rows) / max(total, 1)
    scan_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cipher_counts = Counter(str(r.get("crypto", "UNKNOWN")) for r in rows)
    top_ciphers = cipher_counts.most_common(4)
    top_cipher_txt = " | ".join(f"{name}: {cnt}" for name, cnt in top_ciphers) if top_ciphers else "N/A"
    display_dir = scan_dir
    if len(display_dir) > 55:
        display_dir = "..." + display_dir[-52:]
    if len(top_cipher_txt) > 90:
        top_cipher_txt = top_cipher_txt[:89] + "..."

    fig = plt.figure(figsize=(18, max(8, 2.5 + total * 0.35)),
                     facecolor="#0d1117")
    gs  = GridSpec(3, 4, figure=fig,
                   height_ratios=[1, 0.6, total * 0.35 + 0.5],
                   hspace=0.4, wspace=0.3)

    # ── Header ────────────────────────────────────────────────────────
    ax_hdr = fig.add_subplot(gs[0, :])
    ax_hdr.set_facecolor("#161b22")
    ax_hdr.axis('off')
    ax_hdr.text(0.5, 0.75,
                "🔐  RANSOMWARE ENTROPY DETECTOR — SCAN REPORT",
                ha='center', va='center', color=ACCENT_BLUE,
                fontsize=18, fontweight='bold', fontfamily='monospace',
                transform=ax_hdr.transAxes)
    ax_hdr.text(0.5, 0.30,
                f"Directory: {display_dir}   |   Scanned: {scan_time}"
                "   |   Engine: v2.0 Production-Grade",
                ha='center', va='center', color="#8b949e",
                fontsize=10, fontfamily='monospace',
                transform=ax_hdr.transAxes)
    ax_hdr.text(0.02, 0.08, "Risk Legend:", ha='left', va='center',
                color="#8b949e", fontsize=8.5, fontfamily='monospace',
                transform=ax_hdr.transAxes)
    ax_hdr.text(0.13, 0.08, "LOW", ha='left', va='center',
                color=ACCENT_GRN, fontsize=8.5, fontweight='bold',
                fontfamily='monospace', transform=ax_hdr.transAxes)
    ax_hdr.text(0.18, 0.08, "MEDIUM", ha='left', va='center',
                color=ACCENT_YLW, fontsize=8.5, fontweight='bold',
                fontfamily='monospace', transform=ax_hdr.transAxes)
    ax_hdr.text(0.27, 0.08, "HIGH/CRITICAL", ha='left', va='center',
                color=ACCENT_RED, fontsize=8.5, fontweight='bold',
                fontfamily='monospace', transform=ax_hdr.transAxes)
    ax_hdr.text(0.99, 0.08, f"Top Cipher: {top_cipher_txt}",
                ha='right', va='center', color=ACCENT_YLW,
                fontsize=8.2, fontfamily='monospace',
                transform=ax_hdr.transAxes)
    for spine in ax_hdr.spines.values():
        spine.set_edgecolor("#30363d")

    # ── Stat cards ────────────────────────────────────────────────────
    card_data = [
        ("TOTAL FILES", str(total), ACCENT_BLUE),
        ("SAFE", str(safe_c), ACCENT_GRN),
        ("RANSOMWARE", str(ransom_c), ACCENT_RED),
        ("AVG ENTROPY", f"{avg_h:.3f}", ACCENT_YLW),
    ]
    for ci, (label, val, col) in enumerate(card_data):
        ax = fig.add_subplot(gs[1, ci])
        ax.set_facecolor("#161b22")
        ax.axis('off')
        ax.text(0.5, 0.65, val, ha='center', va='center',
                color=col, fontsize=26, fontweight='bold',
                fontfamily='monospace', transform=ax.transAxes)
        ax.text(0.5, 0.20, label, ha='center', va='center',
                color="#8b949e", fontsize=9, fontfamily='monospace',
                transform=ax.transAxes)
        for sp in ax.spines.values():
            sp.set_edgecolor(col)
            sp.set_linewidth(1.5)

    # ── Bảng file ─────────────────────────────────────────────────────
    ax_tbl = fig.add_subplot(gs[2, :])
    ax_tbl.set_facecolor("#0d1117")
    ax_tbl.axis('off')

    col_labels = [
        "#", "File Name", "Directory", "Size",
        "Entropy", "Block H>7", "RF Prob",
        "Cipher", "Crypto Conf", "Risk", "Status"
    ]
    # Tổng chiều rộng ~= 1.0 để bảng không tràn
    col_widths = [0.02, 0.11, 0.14, 0.05, 0.06, 0.06, 0.06, 0.20, 0.08, 0.07, 0.07]

    y = 0.98
    x_starts = [0.01]
    for w in col_widths[:-1]:
        x_starts.append(x_starts[-1] + w)

    for lbl, xs in zip(col_labels, x_starts):
        ax_tbl.text(xs, y, lbl, va='top', color=ACCENT_BLUE,
                    fontsize=8.5, fontweight='bold', fontfamily='monospace',
                    transform=ax_tbl.transAxes)

    ax_tbl.axhline(y=y - 0.025, color="#30363d", linewidth=0.8,
                   xmin=0.01, xmax=0.99)

    row_h = min(0.85 / max(total, 1), 0.045)
    for ri, row in enumerate(rows):
        y_row = (y - 0.04) - ri * row_h * (0.85 / (total * row_h + 0.001))

        is_ransom = row["status"] == "RANSOMWARE"
        row_bg    = "#2d1114" if is_ransom else "#0d1117"
        if ri % 2 == 0:
            rect = plt.Rectangle((0, y_row - row_h * 0.7), 1, row_h * 0.88,
                                  transform=ax_tbl.transAxes,
                                  facecolor=row_bg, alpha=0.55)
            ax_tbl.add_patch(rect)

        status_col  = ACCENT_RED if is_ransom else ACCENT_GRN
        row_txt_col = "#ffa0a0" if is_ransom else "#e6edf3"

        cipher_txt = str(row.get("crypto", "?"))

        risk_txt = str(row.get("crypto_risk", "UNKNOWN"))
        conf_txt = f'{float(row.get("crypto_conf", 0.0)):.0%}'

        cells = [
            str(ri + 1),
            (row["name"][:14] + "…" if len(row["name"]) > 15 else row["name"]),
            (row["path"][-18:] + "…" if len(row["path"]) > 19 else row["path"]),
            _fmt_size(row["size"]),
            f'{row["entropy"]:.4f}',
            f'{row["h_ratio"]:.1%}',
            f'{row["prob"]:.1%}',
            cipher_txt,
            conf_txt,
            risk_txt,
            row["status"],
        ]

        for xi, (cell, xs) in enumerate(zip(cells, x_starts)):
            risk_col = ACCENT_YLW
            if risk_txt == "LOW":
                risk_col = ACCENT_GRN
            elif risk_txt in ("HIGH", "CRITICAL"):
                risk_col = ACCENT_RED

            if xi == 10:
                col = status_col
            elif xi == 9:
                col = risk_col
            else:
                col = row_txt_col

            fw  = "bold" if xi in (7, 9, 10) else "normal"
            ax_tbl.text(xs, y_row, cell, va='top', color=col,
                        fontsize=7.1, fontweight=fw, fontfamily='monospace',
                        transform=ax_tbl.transAxes)

    # Footer
    fig.text(0.99, 0.01,
             "Hà Quang Minh • PTIT Lab ATTT • Ransomware Entropy Detector v2.0",
             ha='right', color=TEXT_DIM, fontsize=7.5, fontfamily='monospace')

    plt.savefig(save_path, dpi=150, bbox_inches='tight',
                facecolor=fig.get_facecolor())
    plt.close(fig)
    return save_path


# ─────────────────────────────────────────────────────────────────────────────
# CSV export (utility)
# ─────────────────────────────────────────────────────────────────────────────

def export_report_csv(rows: list[dict], save_path: str):
    """
    Xuất danh sách kết quả ra file CSV.

    Args:
        rows      : Danh sách dict kết quả.
        save_path : Đường dẫn file CSV đầu ra.
    """
    fields = ["name", "path", "size", "entropy",
              "h_ratio", "prob", "magic", "status"]
    with open(save_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
