"""기울기 변화 조건 — 노란 선 돌파(A) · A+B(노란 선 & 5>20>40 전환) 매수에 더하기 (사이트 종목 일봉 2020~)
기울기 s_w = 이평선 5일 변화율(%) · 200선은 10일 변화율
조건: 20선 상승 전환(10봉 안 −→+) · 20선 가속(+ & 5일 전보다 큼) · 60선+ · 60선 상승 전환(20봉 안) · 200선 평평 이상(≥ −0.15%)
      · 200선 상승 전환(40봉 안) · 기울기 정배열(20 > 60 > 0) · 큰 흐름(50>200, 비교)
각 조건 단독 / 큰 흐름 상승과 함께 · 매도 사다리 10-30-60 손절 4ATR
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
from research_squeeze2 import roll  # noqa: E402

G = {}


def _init(g):
    global G
    G = g


def one(args):
    sym, mkt = args
    from backend.rotation import COST
    d = G["ind"][sym].dropna(subset=["open", "high", "low", "close"]).reset_index(drop=True)
    if len(d) < 500:
        return []
    o, h, l, c = (d[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    if (c <= 0).any():
        return []
    t = pd.to_datetime(d["date"]).to_numpy()
    pc = sh(c)
    atr = pd.Series(np.fmax(np.fmax(h - l, np.abs(h - pc)), np.abs(l - pc))).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean().to_numpy()
    cs = pd.Series(c)
    m = {w: cs.rolling(w).mean().to_numpy() for w in (5, 10, 20, 30, 40, 50, 60, 200)}
    nz = lambda x: np.nan_to_num(np.asarray(x, float)).astype(bool)  # noqa: E731
    with np.errstate(invalid="ignore", divide="ignore"):
        s20 = (m[20] / sh(m[20], 5) - 1) * 100
        s60 = (m[60] / sh(m[60], 5) - 1) * 100
        s200 = (m[200] / sh(m[200], 10) - 1) * 100
        C = {"없음": np.ones(len(c), bool),
             "20선 상승 전환": nz(s20 > 0) & roll(nz(s20 < 0), 10),
             "20선 가속": nz((s20 > 0) & (s20 > sh(s20, 5))),
             "60선 +": nz(s60 > 0),
             "60선 상승 전환": nz(s60 > 0) & roll(nz(s60 < 0), 20),
             "200선 평평 이상": nz(s200 >= -0.15),
             "200선 상승 전환": nz(s200 > 0) & roll(nz(s200 < 0), 40),
             "기울기 정배열(20>60>0)": nz((s20 > s60) & (s60 > 0)),
             "60선+ & 200선 평평 이상": nz(s60 > 0) & nz(s200 >= -0.15)}
        reg = nz(m[50] > m[200])
        al = nz((m[5] > m[20]) & (m[20] > m[40]))
        B = al & ~sh(al.astype(float)).astype(bool)
        dv, dt, _, _ = E.major_down_line(h, c, atr, 5, 250)
        A = nz((c > dv) & (pc <= sh(dv)) & (dt >= 2))
    AB = (A & roll(B, 6)) | (B & roll(A, 6))
    lad = [m[10], m[30], m[60]]
    rows = []
    for sn, s_ in (("A+B", AB), ("A 노란 선", A)):
        for cn, cm in C.items():
            for rn, rm in (("단독", np.ones(len(c), bool)), ("+큰 흐름 상승", reg)):
                for i, pct, bars in sim(o, l, c, atr, lad, s_ & cm & rm, COST[mkt]):
                    if t[i] < np.datetime64("2020-01-01"):
                        continue
                    y = pd.Timestamp(t[i]).year
                    rows.append((mkt, sym, sn, cn, rn, pct, "2020~21" if y <= 2021 else ("2022~23" if y <= 2023 else "2024~")))
    return rows


def main():
    pd.set_option("display.width", 260); pd.set_option("display.max_rows", 200)
    from config import ASSETS
    from strategy_lab import build_indicator_map
    ind = build_indicator_map()
    jobs = [(a["symbol"], a["market"]) for a in ASSETS if a["symbol"] in ind and a["market"] in ("KOSPI", "KOSDAQ", "US")]
    with Pool(max(1, (os.cpu_count() or 2) - 1), initializer=_init, initargs=({"ind": ind},)) as pool:
        D = pd.DataFrame([r for part in pool.imap_unordered(one, jobs, chunksize=4) for r in part],
                         columns=["시장", "종목", "신호", "기울기", "흐름", "pct", "기간"])
    D.to_csv(ROOT / "research_out" / "slope.csv", index=False)
    for sn in ("A+B", "A 노란 선"):
        out = []
        for (cn, rn), g in D[D.신호 == sn].groupby(["기울기", "흐름"], sort=False):
            g2 = g.sort_values("pct")
            rec = dict(기울기=cn, 흐름=rn, 거래=len(g), 승률=(g.pct > 0).mean() * 100, 평균=g.pct.mean(), 중앙값=g.pct.median(),
                       큰거래1퍼뺀평균=g2.pct.iloc[: max(1, int(len(g2) * 0.99))].mean())
            for p in ("2020~21", "2022~23", "2024~"):
                rec[p] = g[g.기간 == p].pct.mean()
            for mk in ("KOSPI", "KOSDAQ", "US"):
                rec[mk] = g[g.시장 == mk].pct.mean()
            out.append(rec)
        print(f"\n▶ 매수 신호: {sn}")
        print(pd.DataFrame(out).sort_values(["흐름", "평균"], ascending=[True, False]).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
