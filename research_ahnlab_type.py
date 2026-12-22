"""안랩형(큰 흐름 상관없이 20일 최고가 + 5·20·40 간격 ≤ 4% + 거래량 3배) 다듬기 — 손해를 덜 보는 조건 찾기
코스닥 80종목 일봉 2020~ (코스피로 확인) · 더하는 조건(하나 또는 둘):
  장대양봉(몸통 ≥ 1.5ATR) · 고가 마감(종가가 그날 범위 위 25%) · 거래량 5배 · 오래 모임(20일 중 10일+ 간격 ≤ 4%)
  · 200선 평평 이상(10일 −0.3% 이상) · 60선 상승 전환(20일 안 −→+) · RSI < 70 · 과열 아님(20일 상승 < 20%)
  · 지수 20선 위(코스닥/코스피 지수 종가 > 20일선) · 1년 고점에서 30% 안
매도: 사다리(손절 4ATR) / 사다리 + 손절을 신호 봉 저가로(짧게 끊기)
"""
from __future__ import annotations

import itertools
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

G = {}


def _init(g):
    global G
    G = g


def sim(o, h, l, c, atr, sig, lad, cost, lowstop, warm=260):
    out, i, n = [], warm, len(c)
    while i < n - 1:
        if not sig[i] or not np.isfinite(atr[i]) or atr[i] <= 0:
            i += 1; continue
        ei, ep = i + 1, o[i + 1]
        stop = max(l[i], ep - 4 * atr[i]) if lowstop else ep - 4 * atr[i]
        stage, j, xp = 0, ei, None
        while j < n:
            if l[j] <= stop:
                xp = min(o[j], stop) if j > ei else stop; break
            if j + 1 < n:
                st = 0
                while st + 1 < 3 and lad[st][j] >= lad[st + 1][j]:
                    st += 1
                stage = max(stage, st)
                if (np.isfinite(lad[stage][j]) and c[j] < lad[stage][j]) or j - ei + 1 >= 120:
                    xp = o[j + 1]; j += 1; break
            j += 1
        if xp is None:
            xp, j = c[-1], n - 1
        out.append((i, (xp / ep - 1 - 2 * cost) * 100))
        i = j + 1
    return out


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
    cs = pd.Series(c)
    m = {w: cs.rolling(w).mean().to_numpy() for w in (5, 20, 40, 60, 200)}
    with np.errstate(invalid="ignore", divide="ignore"):
        volr = v / pd.Series(v).rolling(20, min_periods=10).mean().shift(1).to_numpy()
        sp = (np.fmax(np.fmax(m[5], m[20]), m[40]) - np.fmin(np.fmin(m[5], m[20]), m[40])) / c
        base = ENT["H20 20일 최고가"] & nz(sh(sp) <= 0.04) & nz(volr >= 3)
        s60 = (m[60] / sh(m[60], 5) - 1) * 100
        dd = cs.diff(); g = dd.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean(); ls = (-dd).clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
        rsi = (100 - 100 / (1 + g / ls)).to_numpy()
        idx = G["idx"]["KOSDAQ" if mkt in ("KOSDAQ", "AHNLAB") else "KOSPI"].reindex(pd.to_datetime(d["date"])).ffill().to_numpy()
        X = {"없음": np.ones(len(c), bool),
             "장대양봉": nz((c - o) >= 1.5 * atr),
             "고가 마감": nz((c - l) >= 0.75 * (h - l)),
             "거래량 5배": nz(volr >= 5),
             "오래 모임": pd.Series(nz(sp <= 0.04).astype(float)).rolling(20).sum().shift(1).to_numpy() >= 10,
             "200선 평평+": nz((m[200] / sh(m[200], 10) - 1) * 100 >= -0.3),
             "60선 상승 전환": nz(s60 > 0) & (pd.Series(nz(s60 < 0).astype(float)).rolling(21, min_periods=1).max().to_numpy() > 0),
             "RSI<70": nz(rsi < 70),
             "과열 아님": nz(c / sh(c, 20) - 1 < 0.20),
             "지수 20선 위": nz(idx > pd.Series(idx).rolling(20).mean().to_numpy()),
             "1년 고점 30% 안": nz(c >= 0.7 * pd.Series(h).rolling(250, min_periods=120).max().to_numpy())}
    rows = []
    keys = list(X)
    combos = [(k,) for k in keys] + [(a, b) for a, b in itertools.combinations(keys[1:], 2)]
    for cb in combos:
        sig = base.copy()
        for k in cb:
            sig &= X[k]
        for xn, lowstop in (("사다리", False), ("사다리+신호봉 저가 손절", True)):
            for i, pct in sim(o, h, l, c, atr, sig, lines["lad"], COST.get(mkt, 0.0025), lowstop):
                if t[i] < np.datetime64("2020-01-01"):
                    continue
                y = pd.Timestamp(t[i]).year
                rows.append((mkt, sym, " + ".join(cb), xn, str(pd.Timestamp(t[i]).date()), pct, "2020~21" if y <= 2021 else ("2022~23" if y <= 2023 else "2024~")))
    return rows


def main():
    pd.set_option("display.width", 260); pd.set_option("display.max_rows", 200)
    from config import ASSETS
    from strategy_lab import build_indicator_map
    import yfinance as yf
    ind = build_indicator_map()
    idx = {}
    for nm, s in (("KOSDAQ", "^KQ11"), ("KOSPI", "^KS11")):
        y = yf.download(s, start="2018-01-01", interval="1d", progress=False, auto_adjust=False)
        y.columns = [q[0] if isinstance(q, tuple) else q for q in y.columns]
        idx[nm] = pd.Series(y.Close.to_numpy(float), index=y.index.tz_localize(None) if y.index.tz is not None else y.index)
    jobs = [(a["symbol"], a["market"], ind[a["symbol"]]) for a in ASSETS if a["symbol"] in ind and a["market"] in ("KOSDAQ", "KOSPI")]
    y = yf.download("053800.KQ", start="2018-06-01", interval="1d", progress=False, auto_adjust=False)
    y.columns = [q[0] if isinstance(q, tuple) else q for q in y.columns]
    y = y.dropna()
    jobs.append(("053800.KQ", "AHNLAB", pd.DataFrame({"date": y.index.strftime("%Y-%m-%d"), "open": y.Open.to_numpy(float), "high": y.High.to_numpy(float),
                                                      "low": y.Low.to_numpy(float), "close": y.Close.to_numpy(float), "volume": y.Volume.to_numpy(float)})))
    with Pool(max(1, (os.cpu_count() or 2) - 1), initializer=_init, initargs=({"idx": idx},)) as pool:
        D = pd.DataFrame([r for part in pool.imap_unordered(one, jobs, chunksize=3) for r in part],
                         columns=["시장", "종목", "조건", "매도", "날짜", "pct", "기간"])
    D.to_csv(ROOT / "research_out" / "ahnlab_type.csv", index=False)
    key = ["조건", "매도"]

    def tab(g):
        a = g.groupby(key).agg(거래=("pct", "size"), 승률=("pct", lambda x: (x > 0).mean() * 100), 평균=("pct", "mean"), 중앙값=("pct", "median"),
                               평균손실=("pct", lambda x: x[x <= 0].mean()))
        a["큰거래1%뺀"] = g.groupby(key).pct.apply(lambda x: x.sort_values().iloc[: max(1, int(len(x) * 0.99))].mean())
        p = g.pivot_table(index=key, columns="기간", values="pct", aggfunc="mean")
        a = pd.concat([a, p], axis=1)
        a["세기간+"] = (p[["2020~21", "2022~23", "2024~"]] > 0).all(axis=1)
        return a

    K, P = tab(D[D.시장 == "KOSDAQ"]), tab(D[D.시장 == "KOSPI"])
    ahn = D[(D.시장 == "AHNLAB") & (D.날짜 >= "2024-01-01")]
    K["코스피_큰거래뺀"] = P.reindex(K.index)["큰거래1%뺀"]
    K["코스피_세기간+"] = P.reindex(K.index)["세기간+"]
    K["안랩_신호"] = ahn.groupby(key).size().reindex(K.index).fillna(0).astype(int)
    K["안랩_9월잡음"] = ahn[(ahn.날짜 >= "2026-09-08") & (ahn.날짜 <= "2026-09-30")].groupby(key).pct.max().reindex(K.index).round(0)
    b = K.loc[("없음", "사다리")]
    print(f"기본(안랩형): 거래 {b.거래:.0f} · 승률 {b.승률:.0f}% · 1회 {b.평균:+.2f}% · 큰거래 뺀 {b['큰거래1%뺀']:+.2f}% · 평균 손실 {b.평균손실:.1f}%")
    ok = K[K["세기간+"] & (K.거래 >= 40)]
    print(f"\n▶ 세 기간 모두 플러스 & 거래 40+ : {len(ok)}개 — 큰 거래 1% 뺀 평균 순 상위 30")
    print(ok.sort_values("큰거래1%뺀", ascending=False).head(30).round(2).to_string())


if __name__ == "__main__":
    main()
