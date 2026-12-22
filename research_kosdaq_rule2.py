"""코스닥 전용 최종 규칙 확인 — 두 갈래를 하나로 (일봉 2020~, 코스닥 80 · 코스피 확인 · 안랩)
매수 = 거래량 ≥ 20일 평균 3배 & [ (노란 선 250일 2번+ 돌파 & 큰 흐름↑)  또는  (20일 최고가 돌파 & 5·20·40 간격 ≤ 4% — 큰 흐름 상관없음, 안랩형) ]
매도: 사다리 10-30-60 · 손절 4ATR · 최대 120봉
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from research_kosdaq_rule import build, sim, sh, nz  # noqa: E402


def rule(o, h, l, c, v):
    atr, lines, ENT, F = build(o, h, l, c, v)
    v3 = F["거래량"]["3배"]
    a = ENT["Y250 긴 노란 선"] & F["흐름"]["큰 흐름↑"]
    b = ENT["H20 20일 최고가"] & F["모임"]["모임 ≤4%"]
    return atr, lines, {"합친 규칙": v3 & (a | b), "갈래1 노란 선+큰 흐름+3배": v3 & a, "갈래2 안랩형(20일 최고가+모임+3배)": v3 & b,
                        "기준: 노란 선+큰 흐름": ENT["Y250 긴 노란 선"] & F["흐름"]["큰 흐름↑"]}


def main():
    pd.set_option("display.width", 250)
    from config import ASSETS
    from strategy_lab import build_indicator_map
    from backend.rotation import COST
    import yfinance as yf
    ind = build_indicator_map()
    rows = []
    srcs = [(a["symbol"], a["market"], ind[a["symbol"]]) for a in ASSETS if a["symbol"] in ind and a["market"] in ("KOSDAQ", "KOSPI")]
    y = yf.download("053800.KQ", start="2018-06-01", interval="1d", progress=False, auto_adjust=False)
    y.columns = [q[0] if isinstance(q, tuple) else q for q in y.columns]
    y = y.dropna()
    srcs.append(("053800.KQ", "AHNLAB", pd.DataFrame({"date": y.index.strftime("%Y-%m-%d"), "open": y.Open, "high": y.High, "low": y.Low, "close": y.Close, "volume": y.Volume}).reset_index(drop=True)))
    for sym, mkt, d in srcs:
        d = d.dropna(subset=["open", "high", "low", "close"]).reset_index(drop=True)
        if len(d) < 500:
            continue
        o, h, l, c, v = (d[k].to_numpy(float) for k in ("open", "high", "low", "close", "volume"))
        if (c <= 0).any():
            continue
        t = pd.to_datetime(d["date"]).to_numpy()
        atr, lines, S = rule(o, h, l, c, v)
        for sn, sig in S.items():
            for i, pct in sim(o, h, l, c, atr, sig, "사다리", lines, COST.get(mkt, 0.0025)):
                if t[i] < np.datetime64("2020-01-01"):
                    continue
                yy = pd.Timestamp(t[i]).year
                rows.append((mkt, sym, sn, str(pd.Timestamp(t[i]).date()), pct, "2020~21" if yy <= 2021 else ("2022~23" if yy <= 2023 else "2024~")))
    D = pd.DataFrame(rows, columns=["시장", "종목", "규칙", "날짜", "pct", "기간"])
    for mk in ("KOSDAQ", "KOSPI"):
        g0 = D[D.시장 == mk]
        out = []
        for sn, g in g0.groupby("규칙", sort=False):
            r = dict(규칙=sn, 거래=len(g), 해마다=round(len(g) / 6.9, 0), 승률=(g.pct > 0).mean() * 100, 평균=g.pct.mean(), 중앙값=g.pct.median(),
                     큰거래1퍼뺀=g.pct.sort_values().iloc[: max(1, int(len(g) * 0.99))].mean(),
                     플러스종목=f"{int((g.groupby('종목').pct.sum() > 0).sum())}/{g.종목.nunique()}")
            for p in ("2020~21", "2022~23", "2024~"):
                r[p] = g[g.기간 == p].pct.mean()
            out.append(r)
        print(f"\n▶ {mk}"); print(pd.DataFrame(out).round(2).to_string(index=False))
    a = D[(D.시장 == "AHNLAB")]
    print("\n▶ 안랩 신호 (2024~)"); print(a[a.날짜 >= "2024-01-01"].round(1).to_string(index=False))


if __name__ == "__main__":
    main()
