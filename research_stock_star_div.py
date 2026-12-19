"""주식 노란 선 알림 신호 — ⭐ 초기 돌파(아직 5>40>60 전) × RSI 상승 다이버전스(신호 전 24봉 안) 겹침과 효과 (59종목 · 1시간봉 2년)"""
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
from research_rsi_div import divergences, recent  # noqa: E402


def main():
    pd.set_option("display.width", 250)
    syms = [s for s, _ in S.US + S.KR]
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
        reg = regd.reindex(pd.DatetimeIndex(pd.to_datetime(t + (9 * 3600 if mk == "KR" else -5 * 3600), unit="s")).normalize(), method="ffill").fillna(False).to_numpy(bool)
        nz = lambda x: np.nan_to_num(np.asarray(x, float)).astype(bool)  # noqa: E731
        with np.errstate(invalid="ignore"):
            buy = nz((c > dv) & (pc <= sh(dv)) & (dt >= 3) & (m[5] > m[25]) & (m[25] > m[75])) & reg
            mid = nz((m[5] > m[40]) & (m[40] > m[60]))
        bull = recent(divergences(h, l, c)["상승"], 24)
        for ei, pct in sim(o, h, l, c, atr, [m[10], m[30], m[60]], buy, *LADX, S.COST[mk], 500):
            i = ei - 1
            rows.append(dict(종목=s, 시장=mk, ts=int(t[ei]), pct=pct, 별=not bool(mid[i]), 다이버=bool(bull[i])))
    D = pd.DataFrame(rows)
    mid_t = D.ts.median()
    D["반"] = np.where(D.ts < mid_t, "앞", "뒤")
    out = []
    for (st, dvv), g in D.groupby(["별", "다이버"]):
        rec = dict(구분=f"{'⭐' if st else '  '} · {'다이버전스 O' if dvv else '다이버전스 X'}", 거래=len(g), 승률=(g.pct > 0).mean() * 100, 평균1회=g.pct.mean(), 중앙값=g.pct.median())
        for k, gg in list(g.groupby("반")) + list(g.groupby("시장")):
            rec[f"{k}"] = gg.pct.mean(); rec[f"{k}_n"] = len(gg)
        out.append(rec)
    print(f"알림 신호 {len(D)}번 · ⭐ {int(D.별.sum())}번 · 다이버전스 {int(D.다이버.sum())}번 · 둘 다 {int((D.별 & D.다이버).sum())}번")
    print(pd.DataFrame(out).round(2).to_string(index=False))
    for nm, mask in (("⭐ 또는 다이버전스", D.별 | D.다이버), ("⭐만 (지금)", D.별), ("다이버전스만 (⭐ 아님)", D.다이버 & ~D.별), ("둘 다 아님", ~D.별 & ~D.다이버)):
        g = D[mask]
        print(f"  {nm}: {len(g)}번 · 승률 {(g.pct > 0).mean() * 100:.0f}% · 1회 {g.pct.mean():+.2f}% · 앞 {g[g.반 == '앞'].pct.mean():+.2f} / 뒤 {g[g.반 == '뒤'].pct.mean():+.2f}"
              f" · 미국 {g[g.시장 == 'US'].pct.mean():+.2f} / 한국 {g[g.시장 == 'KR'].pct.mean():+.2f}")


if __name__ == "__main__":
    main()
