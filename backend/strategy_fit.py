"""전략 적합도 점수 (일봉) — 지금까지 시험으로 효과를 확인한 조건만 더함. 텔레그램 리포트 '🎯 전략 맞춤 순위'에 사용.

  큰 흐름 상승(50일선 > 200일선)            +3   (research_squeeze · research_slope: 결과를 가장 크게 가름)
  노란 선 돌파 (2번+ 닿은 일봉 하락선, 5일 안) +3   (매수 핵심 신호)
  노란 선 바로 아래 (3% 안, 아직 안 넘음)     +1   (돌파 임박)
  5>20>40 정배열 전환 (5일 안)               +2   / 이미 5>20>40 정배열 +1
  노란 선 돌파 + 5>20>40 전환 함께 (5일 안)    +1   (둘 다일 때 가장 좋았음)
  60선 상승 전환 (20일 안 −→+)               +1   (research_slope_fc: 주식·선물·코인 거래당 개선)
  RSI(14) 75 이상                           −1   (과열 뒤 신호는 약했음)
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _sh(a: np.ndarray, k: int = 1) -> np.ndarray:
    return np.r_[np.full(k, np.nan), a[:-k]]


def _recent(x: np.ndarray, n: int) -> bool:
    return bool(np.nan_to_num(np.asarray(x[-n:], float)).any())


def strategy_fit(ind: pd.DataFrame) -> dict:
    """ind: open·high·low·close 일봉 (끝 = 최근). → {score, tags}"""
    from futures_engine.engine import major_down_line

    d = ind.dropna(subset=["high", "low", "close"])
    if len(d) < 260:
        return dict(score=0, tags=[])
    h, l, c = (d[k].to_numpy(float) for k in ("high", "low", "close"))
    pc = _sh(c)
    atr = pd.Series(np.fmax(np.fmax(h - l, np.abs(h - pc)), np.abs(l - pc))).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean().to_numpy()
    cs = pd.Series(c)
    m = {w: cs.rolling(w).mean().to_numpy() for w in (5, 20, 40, 50, 60, 200)}
    dd = cs.diff()
    g = dd.clip(lower=0).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    ls = (-dd).clip(lower=0).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    rsi = float((100 - 100 / (1 + g / ls.replace(0, np.nan))).iloc[-1])
    with np.errstate(invalid="ignore", divide="ignore"):
        dv, dt, _, _ = major_down_line(h, c, atr, 5, 250)
        brk = (c > dv) & (pc <= _sh(dv)) & (dt >= 2)
        al = (m[5] > m[20]) & (m[20] > m[40])
        trn = al & ~np.nan_to_num(_sh(al.astype(float))).astype(bool)
        s60 = (m[60] / _sh(m[60], 5) - 1) * 100
    score, tags = 0, []
    if m[50][-1] > m[200][-1]:
        score += 3; tags.append("큰 흐름↑")
    b5, t5 = _recent(brk, 5), _recent(trn, 5)
    if b5:
        score += 3; tags.append("노란 선 돌파")
    elif np.isfinite(dv[-1]) and dt[-1] >= 2 and c[-1] <= dv[-1] and c[-1] >= dv[-1] * 0.97:
        score += 1; tags.append(f"노란 선 {(1 - c[-1] / dv[-1]) * 100:.1f}% 아래")
    if t5:
        score += 2; tags.append("5>20>40 전환")
    elif bool(al[-1]):
        score += 1; tags.append("5>20>40")
    if b5 and t5:
        score += 1
    if np.isfinite(s60[-1]) and s60[-1] > 0 and _recent(s60[-21:] < 0, 21):
        score += 1; tags.append("60선↑전환")
    if np.isfinite(rsi) and rsi >= 75:
        score -= 1; tags.append(f"과열 RSI {rsi:.0f}")
    return dict(score=int(score), tags=tags)
