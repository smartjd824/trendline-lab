"""코스피에서 찾은 새 ⭐(강한 돌파)가 선물 📐 1시간봉 추세선 전략에도 통하는지 — 나스닥·금·원유 1시간봉(2024-07~, 월물 보정)
기본: 노란 선(3번+) 돌파 & 일봉 큰 흐름(50>200) & 1시간봉 5>25>75 · 사다리 10-30-60 · 손절 4ATR (지금 전략) / 넓은 버전: 노란 선 3번+ 돌파만
⭐: 1시간봉 RSI14 > 66 & 1년 고점(일봉, 전날) 18% 안 & 종가가 1시간봉 60선보다 2.8ATR 위
⭐⭐: ⭐ + (그 종목 일봉 20일 상승률 +3% 이상 또는 일봉 60선 상승 전환)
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

STORE = ROOT / "futures_out" / "futures" / "store"


def sh(a, k=1):
    return np.r_[np.full(k, np.nan), a[:-k]]


def sim(o, l, c, atr, sig, lad, tick, mtv, comm, warm=500):
    res, i, n = [], warm, len(c)
    while i < n - 1:
        if not sig[i] or not np.isfinite(atr[i]):
            i += 1; continue
        ei, ep = i + 1, o[i + 1]
        stop, stage, j, xp, hit = ep - 4 * atr[i], 0, ei, None, False
        while j < n:
            if l[j] <= stop:
                xp, hit = (min(o[j], stop) if j > ei else stop), True; break
            if j + 1 < n:
                st = 0
                while st + 1 < 3 and lad[st][j] >= lad[st + 1][j]:
                    st += 1
                stage = max(stage, st)
                if np.isfinite(lad[stage][j]) and c[j] < lad[stage][j]:
                    xp = o[j + 1]; j += 1; break
            j += 1
        if xp is None:
            xp, j = c[-1], n - 1
        ticks = (xp - ep) / tick - 2 - (1 if hit else 0)
        res.append((i, (ticks * mtv - comm) / (1.5 * atr[i] / tick * mtv), (xp / ep - 1) * 100))
        i = j + 1
    return res


def main():
    pd.set_option("display.width", 220)
    rows = []
    for spec in E.FUTURES:
        safe = spec["symbol"].replace("=", "_")
        raw = pd.read_csv(STORE / "continuous" / f"{safe}_60m.csv")
        d, _ = E.apply_rolls(raw[["ts_utc", "open", "high", "low", "close", "volume"]], E.detect_rolls(spec, raw, STORE, []))
        d = d.sort_values("ts_utc").reset_index(drop=True)
        o, h, l, c = (d[k].to_numpy(float) for k in ("open", "high", "low", "close"))
        t = d.ts_utc.to_numpy(np.int64)
        pc = sh(c)
        atr = pd.Series(np.fmax(np.fmax(h - l, np.abs(h - pc)), np.abs(l - pc))).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean().to_numpy()
        y = yf.download(spec["symbol"], start="2022-01-01", interval="1d", progress=False, auto_adjust=False)
        y.columns = [q[0] if isinstance(q, tuple) else q for q in y.columns]
        y = y.dropna(subset=["Close"])
        dc = pd.Series(y.Close.to_numpy(float), index=y.index.tz_localize(None) if y.index.tz is not None else y.index)
        dh = pd.Series(y.High.to_numpy(float), index=dc.index)
        d1 = pd.DataFrame({"ts_utc": dc.index.tz_localize("UTC").as_unit("s").astype("int64"), "close": dc.to_numpy(), "complete": True})
        reg = E.regime_on_hours(d1, t)
        day = pd.DatetimeIndex(pd.to_datetime(t, unit="s")).normalize()
        hi = ((dc / dh.rolling(250, min_periods=120).max() - 1) * 100).shift(1).reindex(day, method="ffill").to_numpy()
        r20 = (dc.pct_change(20) * 100).shift(1).reindex(day, method="ffill").to_numpy()
        dm60 = dc.rolling(60).mean(); s60 = dm60 / dm60.shift(5) - 1
        d60t = ((s60 > 0) & (s60 < 0).rolling(21, min_periods=1).max().astype(bool)).shift(1).reindex(day, method="ffill").fillna(False).to_numpy(bool)
        cs = pd.Series(c)
        m = {w: cs.rolling(w).mean().to_numpy() for w in (5, 10, 25, 30, 60, 75)}
        r14 = rsi(c, 14)
        dv, dt, _, _ = E.major_down_line(h, c, atr)
        with np.errstate(invalid="ignore"):
            brk = np.nan_to_num(((c > dv) & (pc <= sh(dv)) & (dt >= 3)).astype(float)).astype(bool)
            al = np.nan_to_num(((m[5] > m[25]) & (m[25] > m[75])).astype(float)).astype(bool)
            star = np.nan_to_num(((r14 > 65.9) & (hi > -18.3) & ((c - m[60]) / atr > 2.78)).astype(float)).astype(bool)
        star2 = star & (np.nan_to_num(r20 >= 3.01).astype(bool) | d60t)
        lad = [m[10], m[30], m[60]]
        mid = t[len(t) // 2]
        for nm, sig in (("지금 전략", brk & reg & al), ("넓은 버전(노란 선만)", brk)):
            for i, R, pct in sim(o, l, c, atr, sig, lad, spec["tick"], spec["micro_tick_value"], spec["comm_micro"]):
                rows.append(dict(종목=spec["code"], 버전=nm, R=R, pct=pct, 별=bool(star[i]), 별2=bool(star2[i]), 뒤=t[i] >= mid))
    T = pd.DataFrame(rows)
    out = []
    for (v,), g in T.groupby(["버전"]):
        for nm, m_ in (("전체", np.ones(len(g), bool)), ("⭐", g.별.to_numpy()), ("⭐⭐", g.별2.to_numpy()), ("표시 없음", ~g.별.to_numpy())):
            x = g[m_]
            out.append(dict(버전=v, 구분=nm, 거래=len(x), 승률=(x.R > 0).mean() * 100 if len(x) else np.nan, 평균R=x.R.mean(), 평균수익률=x.pct.mean(),
                            앞=x[~x.뒤].R.mean(), 뒤=x[x.뒤].R.mean(), **{s: x[x.종목 == s].R.mean() for s in ("NQ", "GC", "CL")}))
    print(pd.DataFrame(out).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
