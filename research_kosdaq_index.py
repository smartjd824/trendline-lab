"""코스닥 지수(^KQ11) 자체로 전략 시험 — 일봉 (야후 최대 기간), ETF로 따라 한다고 보고 비용 한쪽 0.05%
보유형: 그냥 보유 · 50>200일 때만 보유 · 종가>200일선일 때만 보유 (신호 다음 날 시가에 사고팖)
매매형(사다리 10-30-60 · 손절 4ATR · 최대 120일): 노란 선 2번+/3번+ 돌파 & 50>200 · 노란 선 & 60선 상승 전환 · 5>20>40 전환 & 50>200
        · 정배열(5>60>40→5>40>60 & 200선 위 & MACD 0선·시그널 위) · RSI5<25 & 200선 위 (5일선 위 마감이면 매도, 최대 10일)
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import futures_engine.engine as E  # noqa: E402
from research_rsi_5m import rsi  # noqa: E402

COST = 0.0005


def sh(a, k=1):
    return np.r_[np.full(k, np.nan), a[:-k]]


def nz(x):
    return np.nan_to_num(np.asarray(x, float)).astype(bool)


def stats(r, dates):
    """r: 하루 수익률 배열 → 연복리 · 최대 낙폭 · 시기별 연복리"""
    eq = np.cumprod(1 + r)
    yrs = len(r) / 252
    out = dict(연복리=(eq[-1] ** (1 / yrs) - 1) * 100, 낙폭=(eq / np.maximum.accumulate(eq) - 1).min() * 100)
    for nm, a, b in (("~2009", "1900", "2010"), ("2010~19", "2010", "2020"), ("2020~", "2020", "2100")):
        m = (dates >= a) & (dates < b)
        if m.sum() > 50:
            e = np.prod(1 + r[m]); out[nm] = (e ** (252 / m.sum()) - 1) * 100
    return out


def hold_series(o, c, inpos):
    """inpos[i]: i일 종가 기준 판단 → i+1일 시가부터 반영. 하루 수익률(시가→시가 근사: 종가→종가 + 바뀌는 날 비용)."""
    pos = np.r_[0, inpos[:-1].astype(float)]
    r = np.r_[0, c[1:] / c[:-1] - 1] * pos
    r -= np.abs(np.diff(np.r_[0, pos])) * COST
    return r


def trades_series(o, h, l, c, atr, sig, lad, mode="lad", ma5=None):
    n = len(c)
    pos = np.zeros(n)
    tr, i = [], 260
    while i < n - 1:
        if not sig[i] or not np.isfinite(atr[i]):
            i += 1; continue
        ei, ep = i + 1, o[i + 1]
        stop = ep - (4 if mode == "lad" else 3) * atr[i]
        stage, j, xp = 0, ei, None
        while j < n:
            if l[j] <= stop:
                xp = min(o[j], stop) if j > ei else stop; break
            if j + 1 < n:
                if mode == "lad":
                    st = 0
                    while st + 1 < 3 and lad[st][j] >= lad[st + 1][j]:
                        st += 1
                    stage = max(stage, st)
                    ex = np.isfinite(lad[stage][j]) and c[j] < lad[stage][j]
                    cap = 120
                else:
                    ex = c[j] > ma5[j]; cap = 10
                if ex or j - ei + 1 >= cap:
                    xp = o[j + 1]; j += 1; break
            j += 1
        if xp is None:
            xp, j = c[-1], n - 1
        tr.append((i, (xp / ep - 1 - 2 * COST) * 100))
        pos[ei:j] = 1
        i = j + 1
    return tr, pos


def main():
    pd.set_option("display.width", 230)
    y = yf.download("^KQ11", period="max", interval="1d", progress=False, auto_adjust=False)
    y.columns = [q[0] if isinstance(q, tuple) else q for q in y.columns]
    y = y.dropna(subset=["Open", "High", "Low", "Close"])
    y = y[y.Close > 0]
    o, h, l, c = (y[k].to_numpy(float) for k in ("Open", "High", "Low", "Close"))
    o = np.where(o > 0, o, c)
    dates = y.index.strftime("%Y-%m-%d").to_numpy()
    print(f"코스닥 지수 {dates[0]} ~ {dates[-1]} · {len(c)}일")
    pc = sh(c)
    atr = pd.Series(np.fmax(np.fmax(h - l, np.abs(h - pc)), np.abs(l - pc))).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean().to_numpy()
    cs = pd.Series(c)
    m = {w: cs.rolling(w).mean().to_numpy() for w in (5, 10, 20, 30, 40, 50, 60, 200)}
    macd = (cs.ewm(span=12, adjust=False).mean() - cs.ewm(span=26, adjust=False).mean()).to_numpy()
    sg = pd.Series(macd).ewm(span=9, adjust=False).mean().to_numpy()
    r5 = rsi(c, 5)
    with np.errstate(invalid="ignore", divide="ignore"):
        reg = nz(m[50] > m[200])
        a200 = nz(c > m[200])
        dv, dt, _, _ = E.major_down_line(h, c, atr, 5, 250)
        y2 = nz((c > dv) & (pc <= sh(dv)) & (dt >= 2)); y3 = y2 & nz(dt >= 3)
        s60 = (m[60] / sh(m[60], 5) - 1) * 100
        t60 = nz(s60 > 0) & (pd.Series(nz(s60 < 0).astype(float)).rolling(21, min_periods=1).max().to_numpy() > 0)
        al = nz((m[5] > m[20]) & (m[20] > m[40])); B = al & ~nz(sh(al.astype(float)))
        ready = (m[5] > m[60]) & (m[60] > m[40])
        maev = nz((m[5] > m[40]) & (m[40] > m[60]) & nz(sh(ready.astype(float)))) & a200 & nz((macd > 0) & (macd > sg))
    lad = [m[10], m[30], m[60]]
    rows = []
    bh = np.r_[0, c[1:] / c[:-1] - 1]
    rows.append(dict(전략="그냥 보유", **stats(bh, dates), 거래=np.nan, 승률=np.nan, 보유비율=100))
    for nm, inp in (("50>200일 때만 보유", reg), ("종가>200일선일 때만 보유", a200)):
        r = hold_series(o, c, inp)
        rows.append(dict(전략=nm, **stats(r, dates), 거래=int(np.abs(np.diff(inp.astype(int))).sum() / 2), 승률=np.nan, 보유비율=inp.mean() * 100))
    S = {"노란 선 2번+ & 50>200": y2 & reg, "노란 선 3번+ & 50>200": y3 & reg, "노란 선 2번+ & 60선 상승 전환": y2 & t60,
         "노란 선 2번+ (조건 없음)": y2, "5>20>40 전환 & 50>200": B & reg, "정배열(비트코인형)": maev}
    for nm, sig in S.items():
        tr, pos = trades_series(o, h, l, c, atr, sig, lad)
        r = np.r_[0, c[1:] / c[:-1] - 1] * np.r_[0, pos[:-1]]
        p = np.array([x[1] for x in tr])
        rows.append(dict(전략=nm, **stats(r, dates), 거래=len(p), 승률=(p > 0).mean() * 100 if len(p) else np.nan, 보유비율=pos.mean() * 100))
    tr, pos = trades_series(o, h, l, c, atr, nz(r5 < 25) & a200, lad, mode="dip", ma5=m[5])
    r = np.r_[0, c[1:] / c[:-1] - 1] * np.r_[0, pos[:-1]]
    p = np.array([x[1] for x in tr])
    rows.append(dict(전략="RSI5<25 눌림 (200선 위)", **stats(r, dates), 거래=len(p), 승률=(p > 0).mean() * 100, 보유비율=pos.mean() * 100))
    print(pd.DataFrame(rows).round(1).to_string(index=False))
    print("\n(연복리·시기별은 % / 연 · 매매형은 보유한 날만 지수 수익을 받는다고 근사 · 현금 이자 없음)")


if __name__ == "__main__":
    main()
