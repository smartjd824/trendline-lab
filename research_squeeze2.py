"""이평선 모임 관심 조건을 더 엄격하게 — research_squeeze 후속 (사이트 종목 일봉 2020~)
매수 신호: A 노란 선 돌파(2번+) · A+B(노란 선 돌파 & 5>20>40 전환이 5봉 안에 함께) · 매도 사다리 10-30-60 손절 4ATR
관심 조건 (신호 직전 5봉 안에 만족):
  기본5%       : 최근 40봉 안 5>40>20 & 간격(5·20·40) ≤ 5% & 40봉 최대 간격의 절반 이하 (지난번)
  간격3% / 간격2% : 5>40>20 이력 & 간격 ≤ 3% / 2%
  간격2%(이력X)  : 간격 ≤ 2% 만
  오래 모임      : 최근 20봉 중 10봉+ 간격 ≤ 3%
  넉달 최저 간격  : 간격이 최근 120봉 중 가장 좁은 10% 안 & ≤ 3%
  거래량 2배     : 신호 봉 거래량 ≥ 20봉 평균 2배 (+간격 ≤ 3%)
  장기선 아래     : 간격 ≤ 3% & 종가가 150·200일선 아래 5% 안 (안랩 9/11 모양)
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
import futures_engine.engine as E  # noqa: E402
from research_squeeze import sim, sh  # noqa: E402

G = {}


def _init(g):
    global G
    G = g


def roll(x, n):
    return pd.Series(np.asarray(x, float)).rolling(n, min_periods=1).max().to_numpy() > 0


def one(args):
    sym, mkt = args
    from backend.rotation import COST
    d = G["ind"][sym].dropna(subset=["open", "high", "low", "close"]).reset_index(drop=True)
    if len(d) < 500:
        return []
    o, h, l, c, v = (d[k].to_numpy(float) for k in ("open", "high", "low", "close", "volume"))
    if (c <= 0).any():
        return []
    t = pd.to_datetime(d["date"]).to_numpy()
    pc = sh(c)
    atr = pd.Series(np.fmax(np.fmax(h - l, np.abs(h - pc)), np.abs(l - pc))).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean().to_numpy()
    cs = pd.Series(c)
    m = {w: cs.rolling(w).mean().to_numpy() for w in (5, 10, 20, 30, 40, 50, 60, 150, 200)}
    nz = lambda x: np.nan_to_num(np.asarray(x, float)).astype(bool)  # noqa: E731
    with np.errstate(invalid="ignore", divide="ignore"):
        hist = roll(nz((m[5] > m[40]) & (m[40] > m[20])), 40)
        sp = (np.fmax(np.fmax(m[5], m[20]), m[40]) - np.fmin(np.fmin(m[5], m[20]), m[40])) / c
        smax = pd.Series(sp).rolling(40, min_periods=20).max().to_numpy()
        q10 = pd.Series(sp).rolling(120, min_periods=60).quantile(0.1).to_numpy()
        long_cnt = pd.Series(nz(sp <= 0.03).astype(float)).rolling(20).sum().to_numpy()
        volr = v / pd.Series(v).rolling(20, min_periods=10).mean().shift(1).to_numpy()
        lng = np.fmin(m[150], m[200])
        below_long = nz((c < np.fmax(m[150], m[200])) & (c >= 0.95 * lng))
        W = {"없음": np.ones(len(c), bool),
             "기본5%": hist & nz(sp <= 0.05) & nz(sp <= 0.5 * smax),
             "간격3%": hist & nz(sp <= 0.03),
             "간격2%": hist & nz(sp <= 0.02),
             "간격2%(이력X)": nz(sp <= 0.02),
             "오래 모임": nz(long_cnt >= 10),
             "넉달 최저 간격": nz(sp <= q10) & nz(sp <= 0.03),
             "장기선 아래": nz(sp <= 0.03) & below_long}
        vol2 = nz(volr >= 2)
        al = nz((m[5] > m[20]) & (m[20] > m[40]))
        B = al & ~sh(al.astype(float)).astype(bool)
        dv, dt, _, _ = E.major_down_line(h, c, atr, 5, 250)
        A = nz((c > dv) & (pc <= sh(dv)) & (dt >= 2))
        reg = nz(m[50] > m[200])
    AB = (A & roll(B, 6)) | (B & roll(A, 6))
    lad = [m[10], m[30], m[60]]
    rows = []
    for sn, s_ in (("A 노란 선", A), ("A+B", AB)):
        for wn, wm in list(W.items()) + [("거래량 2배(+간격3%)", None)]:
            cond = (roll(W["간격3%"] | (nz(sp <= 0.03)), 6) & vol2) if wm is None else roll(wm, 6)
            for i, pct, bars in sim(o, l, c, atr, lad, s_ & cond, COST[mkt]):
                if t[i] < np.datetime64("2020-01-01"):
                    continue
                y = pd.Timestamp(t[i]).year
                rows.append((mkt, sym, sn, wn, "상승" if reg[i] else "하락", pct,
                             "2020~21" if y <= 2021 else ("2022~23" if y <= 2023 else "2024~")))
    return rows


def main():
    pd.set_option("display.width", 260); pd.set_option("display.max_rows", 200)
    from config import ASSETS
    from strategy_lab import build_indicator_map
    ind = build_indicator_map()
    jobs = [(a["symbol"], a["market"]) for a in ASSETS if a["symbol"] in ind and a["market"] in ("KOSPI", "KOSDAQ", "US")]
    with Pool(max(1, (os.cpu_count() or 2) - 1), initializer=_init, initargs=({"ind": ind},)) as pool:
        D = pd.DataFrame([r for part in pool.imap_unordered(one, jobs, chunksize=4) for r in part],
                         columns=["시장", "종목", "신호", "관심", "큰흐름", "pct", "기간"])
    D.to_csv(ROOT / "research_out" / "squeeze2.csv", index=False)
    order = ["없음", "기본5%", "간격3%", "간격2%", "간격2%(이력X)", "오래 모임", "넉달 최저 간격", "거래량 2배(+간격3%)", "장기선 아래"]
    for sn in ("A+B", "A 노란 선"):
        g0 = D[D.신호 == sn]
        out = []
        for wn in order:
            g = g0[g0.관심 == wn]
            rec = dict(관심=wn, 거래=len(g), 승률=(g.pct > 0).mean() * 100, 평균=g.pct.mean(), 중앙값=g.pct.median())
            for p in ("2020~21", "2022~23", "2024~"):
                rec[p] = g[g.기간 == p].pct.mean()
            for r in ("상승", "하락"):
                rec[f"흐름{r}"] = g[g.큰흐름 == r].pct.mean(); rec[f"흐름{r}_n"] = int((g.큰흐름 == r).sum())
            for mk in ("KOSPI", "KOSDAQ", "US"):
                rec[mk] = g[g.시장 == mk].pct.mean()
            out.append(rec)
        print(f"\n▶ 매수 신호: {sn} — 관심 조건별 1회 평균 %")
        print(pd.DataFrame(out).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
