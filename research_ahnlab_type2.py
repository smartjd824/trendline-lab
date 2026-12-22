"""안랩형 매수 신호를 노란 선으로 바꿔 비교 — 코스닥 80 · 코스피 확인 · 안랩 (일봉 2020~)
공통: 거래량 3배 · 이평선 모임(5·20·40 간격 ≤ 4%, 전날) · 큰 흐름 상관없이 · 사다리 매도 손절 4ATR
매수 신호: H20 20일 최고가 / Y120 짧은 노란 선(2번+) / Y250 긴 노란 선(2번+) / 노란 선(둘 중 하나) & 20일 최고가 / 노란 선 또는 20일 최고가
더하는 조건: 없음 / 고가 마감 + 1년 고점 30% 안
"""
from __future__ import annotations

import os
import sys
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from research_kosdaq_rule import build, sh, nz  # noqa: E402
from research_ahnlab_type import sim  # noqa: E402


def one(args):
    sym, mkt, d = args
    from backend.rotation import COST
    d = d.dropna(subset=["open", "high", "low", "close"]).reset_index(drop=True)
    if len(d) < 500:
        return []
    o, h, l, c, v = (d[k].to_numpy(float) for k in ("open", "high", "low", "close", "volume"))
    if (c <= 0).any():
        return []
    t = pd.to_datetime(d["date"]).to_numpy()
    atr, lines, ENT, F = build(o, h, l, c, v)
    base = F["거래량"]["3배"] & F["모임"]["모임 ≤4%"]
    Y = ENT["Y120 짧은 노란 선"] | ENT["Y250 긴 노란 선"]
    S = {"H20 20일 최고가": ENT["H20 20일 최고가"], "Y120 짧은 노란 선": ENT["Y120 짧은 노란 선"], "Y250 긴 노란 선": ENT["Y250 긴 노란 선"],
         "노란 선 & 20일 최고가": Y & ENT["H20 20일 최고가"], "노란 선 또는 20일 최고가": Y | ENT["H20 20일 최고가"]}
    with np.errstate(invalid="ignore"):
        extra = nz((c - l) >= 0.75 * (h - l)) & nz(c >= 0.7 * pd.Series(h).rolling(250, min_periods=120).max().to_numpy())
    rows = []
    for sn, ss in S.items():
        for xn, xm in (("없음", np.ones(len(c), bool)), ("+고가 마감+1년 고점 30% 안", extra)):
            for i, pct in sim(o, h, l, c, atr, ss & base & xm, lines["lad"], COST.get(mkt, 0.0025), False):
                if t[i] < np.datetime64("2020-01-01"):
                    continue
                y = pd.Timestamp(t[i]).year
                rows.append((mkt, sym, sn, xn, str(pd.Timestamp(t[i]).date()), pct, "2020~21" if y <= 2021 else ("2022~23" if y <= 2023 else "2024~")))
    return rows


def main():
    pd.set_option("display.width", 250)
    from config import ASSETS
    from strategy_lab import build_indicator_map
    import yfinance as yf
    ind = build_indicator_map()
    jobs = [(a["symbol"], a["market"], ind[a["symbol"]]) for a in ASSETS if a["symbol"] in ind and a["market"] in ("KOSDAQ", "KOSPI")]
    y = yf.download("053800.KQ", start="2018-06-01", interval="1d", progress=False, auto_adjust=False)
    y.columns = [q[0] if isinstance(q, tuple) else q for q in y.columns]
    y = y.dropna()
    jobs.append(("053800.KQ", "AHNLAB", pd.DataFrame({"date": y.index.strftime("%Y-%m-%d"), "open": y.Open.to_numpy(float), "high": y.High.to_numpy(float),
                                                      "low": y.Low.to_numpy(float), "close": y.Close.to_numpy(float), "volume": y.Volume.to_numpy(float)})))
    with Pool(max(1, (os.cpu_count() or 2) - 1)) as pool:
        D = pd.DataFrame([r for part in pool.imap_unordered(one, jobs, chunksize=3) for r in part], columns=["시장", "종목", "신호", "조건", "날짜", "pct", "기간"])
    out = []
    for (sn, xn), g in D.groupby(["신호", "조건"], sort=False):
        k = g[g.시장 == "KOSDAQ"]; p = g[g.시장 == "KOSPI"]; a = g[(g.시장 == "AHNLAB") & (g.날짜 >= "2024-01-01")]
        r = dict(신호=sn, 조건=xn, 거래=len(k), 해마다=round(len(k) / 6.9), 승률=(k.pct > 0).mean() * 100, 평균=k.pct.mean(),
                 큰거래뺀=k.pct.sort_values().iloc[: max(1, int(len(k) * 0.99))].mean(), 평균손실=k.pct[k.pct <= 0].mean())
        for per in ("2020~21", "2022~23", "2024~"):
            r[per] = k[k.기간 == per].pct.mean()
        r["코스피_큰거래뺀"] = p.pct.sort_values().iloc[: max(1, int(len(p) * 0.99))].mean() if len(p) else np.nan
        r["안랩_신호"] = len(a)
        nine = a[(a.날짜 >= "2026-09-08") & (a.날짜 <= "2026-09-30")]
        r["안랩_9월"] = f"{nine.pct.max():+.0f}% ({nine.날짜.min()})" if len(nine) else "못 잡음"
        out.append(r)
    print(pd.DataFrame(out).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
