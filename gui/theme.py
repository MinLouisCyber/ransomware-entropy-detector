"""
gui/theme.py
============
Design tokens — Premium Electric Navy Theme v3.0
"""

# ─────────────────────────────────────────────────────────────────────────────
# BACKGROUND LAYERS
# ─────────────────────────────────────────────────────────────────────────────
BG_BASE     = "#070b14"    # Deepest background
BG_DARK     = "#0a0f1e"    # Main app background
BG_MID      = "#0f1629"    # Surface / panel
BG_LIGHT    = "#1a2035"    # Card / widget
BG_HOVER    = "#1e2845"    # Hover state
BORDER      = "#1e2d4a"    # Subtle border
BORDER_HL   = "#2a4070"    # Highlighted border

# ─────────────────────────────────────────────────────────────────────────────
# ACCENT COLORS
# ─────────────────────────────────────────────────────────────────────────────
ACCENT_CYAN  = "#00d4ff"   # Primary — Electric Cyan
ACCENT_BLUE  = "#3b82f6"   # Secondary Blue
ACCENT_RED   = "#ff3366"   # Danger / Ransomware
ACCENT_GRN   = "#00e676"   # Safe / Success
ACCENT_YLW   = "#ffd740"   # Warning
ACCENT_PURP  = "#a855f7"   # Purple accent
ACCENT_ORG   = "#ff6b35"   # Orange accent

# Softer versions (for backgrounds)
RED_BG      = "#1a0010"
GRN_BG      = "#001a0d"
YLW_BG      = "#1a1200"
CYAN_BG     = "#001a22"

# ─────────────────────────────────────────────────────────────────────────────
# TEXT
# ─────────────────────────────────────────────────────────────────────────────
TEXT_PRI    = "#e8f0ff"    # Primary text
TEXT_SEC    = "#7a93c0"    # Secondary text
TEXT_DIM    = "#3a4f72"    # Dimmed text
TEXT_CYAN   = "#00d4ff"    # Cyan text

# ─────────────────────────────────────────────────────────────────────────────
# FONTS
# ─────────────────────────────────────────────────────────────────────────────
FONT_TITLE   = ("Segoe UI", 18, "bold")
FONT_TITLE_S = ("Segoe UI", 13, "bold")
FONT_MONO    = ("Consolas", 11)
FONT_MONO_S  = ("Consolas", 9)
FONT_BOLD    = ("Segoe UI Semibold", 11, "bold")
FONT_REG     = ("Segoe UI", 10)
FONT_SMALL   = ("Segoe UI", 9)
FONT_HUGE    = ("Segoe UI", 28, "bold")
FONT_LARGE   = ("Segoe UI", 20, "bold")


# ─────────────────────────────────────────────────────────────────────────────
# Helper functions
# ─────────────────────────────────────────────────────────────────────────────

def _fmt_size(n: int) -> str:
    """Chuyển bytes thành chuỗi đọc được: '1.5 MB'."""
    for unit in ('B', 'KB', 'MB', 'GB', 'TB'):
        if n < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} PB"


def _entropy_bar(h: float, width: int = 20) -> str:
    """Tạo thanh entropy bằng ký tự Unicode block: '████░░░░'."""
    filled = int(round(h / 8.0 * width))
    return "█" * filled + "░" * (width - filled)
