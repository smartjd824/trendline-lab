"""주식 노란 선 알림(📈📐) 신호 중 '정배열 전환(5>60>40 → 5>40>60)'이 같이 나온 것(⭐)이 더 좋은지 — 알림 59종목 · 1시간봉 2년
알림 규칙 그대로: 노란 선 3번+ 돌파 + 일봉 큰 흐름(50>200) + 1시간봉 5>25>75 정배열 · 사다리 10→30→60 · 손절 4ATR
⭐ 정의: A 신호 전 24봉 안에 정배열 전환 / B 48봉 안 / C 신호 순간 5>40>60 정배열 상태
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
from futures_engine import stock_tl_engine as S  # noqa: E402
from research_stock_ma_cross import sim, sh, LADX  # noqa: E402


def main():
    pd.set_option("display.width", 250)
    syms = [s for s, _ in S.US + S.KR]
    names = dict(S.US + S.KR)
    H = yf.download(syms, period="730d", interval="1h", group_by="ticker", auto_adjust=True, progress=False, threads=True)
    Dd = yf.download(syms, period="5y", interval="1d", group_by="ticker", auto_adjust=True, progress=False, threads=True)
    rows = []
    for s in syms:
        try:
            h1, d1 = S._flat(H, s), S._flat(Dd, s)
        except Exception:  # noqa: BLE001
            continue
        if len(h1) < 1500 or len(d1) < 300:
            continue
        mk = "KR" if s.endswith(".KS") else "US"
        o, h, l, c = (h1[k].to_numpy(float) for k in ("Open", "High", "Low", "Close"))
        t = h1.index.tz_convert("UTC").as_unit("s").astype("int64").to_numpy()
        pc = sh(c)
        atr = pd.Series(np.fmax(np.fmax(h - l, np.abs(h - pc)), np.abs(l - pc))).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean().to_numpy()
        dv, dt, _, _ = E.major_down_line(h, c, atr)
        cs = pd.Series(c)
        m = {w: cs.rolling(w).mean().to_numpy() for w in (5, 10, 25, 30, 40, 60, 75)}
        dc = pd.Series(d1.Close.to_numpy(float), index=(d1.index.tz_localize(None) if d1.index.tz is not None else d1.index).normalize())
        regd = (dc.rolling(50).mean() > dc.rolling(200).mean()).shift(1)
        day = pd.DatetimeIndex(pd.to_datetime(t + (9 * 3600 if mk == "KR" else -5 * 3600), unit="s")).normalize()
        reg = regd.reindex(day, method="ffill").fillna(False).to_numpy(bool)
        nz = lambda x: np.nan_to_num(np.asarray(x, float)).astype(bool)  # noqa: E731
        with np.errstate(invalid="ignore"):
            al = nz((m[5] > m[25]) & (m[25] > m[75]))
            buy = nz((c > dv) & (pc <= sh(dv)) & (dt >= 3)) & reg & al
            ready = (m[5] > m[60]) & (m[60] > m[40])
            aligned = nz((m[5] > m[40]) & (m[40] > m[60]))
            ev = aligned & sh(ready.astype(float)).astype(bool)
        ev24 = pd.Series(ev.astype(float)).rolling(25, min_periods=1).max().to_numpy() > 0
        ev48 = pd.Series(ev.astype(float)).rolling(49, min_periods=1).max().to_numpy() > 0
        cost = S.COST[mk]
        for ei, pct in sim(o, h, l, c, atr, [m[10], m[30], m[60]], buy, *LADX, cost, 500):
            i = ei - 1
            rows.append(dict(종목=names[s], 시장=mk, ts=int(t[ei]), pct=pct, A=bool(ev24[i]), B=bool(ev48[i]), C=bool(aligned[i])))
    D = pd.DataFrame(rows)
    D.to_csv(ROOT / "research_out" / "stock_star.csv", index=False)
    mid = D.ts.median()
    D["반"] = np.where(D.ts < mid, "앞 1년", "뒤 1년")
    print(f"알림 신호(거래) {len(D)}번 · {D.종목.nunique()}종목 · 전체 1회 평균 {D.pct.mean():+.2f}% · 승률 {(D.pct > 0).mean() * 100:.0f}%")
    for k, nm in (("A", "⭐A 24봉 안 정배열 전환"), ("B", "⭐B 48봉 안 정배열 전환"), ("C", "⭐C 신호 순간 5>40>60")):
        out = []
        for flag in (True, False):
            g = D[D[k] == flag]
            rec = {"구분": ("⭐" if flag else "나머지"), "거래": len(g), "승률": (g.pct > 0).mean() * 100, "1회평균": g.pct.mean(), "중앙값": g.pct.median()}
            for part, gg in list(g.groupby("반")) + list(g.groupby("시장")):
                rec[f"{part}_평균"] = gg.pct.mean(); rec[f"{part}_n"] = len(gg)
            out.append(rec)
        print(f"\n▶ {nm}")
        print(pd.DataFrame(out).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
