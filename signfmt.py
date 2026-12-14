"""알림 문구용 손익 표시: 부호(+/−)와 색 표시(🟢 이익 · 🔴 손해 · ⚪ 본전)를 항상 붙임."""

from __future__ import annotations


def _sgn(v: float, d: int) -> tuple[float, str]:
    r = round(float(v), d)
    return r, ("+" if r > 0 else "-" if r < 0 else "±")


def mark(v: float, d: int = 1) -> str:
    r, _ = _sgn(v, d)
    return "🟢" if r > 0 else "🔴" if r < 0 else "⚪"


def word(v: float, d: int = 1) -> str:
    r, _ = _sgn(v, d)
    return "이익" if r > 0 else "손해" if r < 0 else "본전"


def usd(v: float, d: int = 0) -> str:
    r, s = _sgn(v, d)
    return f"{s}${abs(r):,.{d}f}"


def pct(v: float, d: int = 1) -> str:
    r, s = _sgn(v, d)
    return f"{s}{abs(r):,.{d}f}%"


def pl_usd(v: float, d: int = 0) -> str:
    """예: '🟢 +$1,234 이익' / '🔴 -$1,170 손해'"""
    return f"{mark(v, d)} {usd(v, d)} {word(v, d)}"


def pl_pct(v: float, d: int = 1) -> str:
    """예: '🟢 +3.2%' / '🔴 -3.2%'"""
    return f"{mark(v, d)} {pct(v, d)}"
