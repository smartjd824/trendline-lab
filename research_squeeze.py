"""이평선 모임(관심 종목) → 노란 선 돌파 / 5>20>40 정배열 매수 — 사이트 종목(코스피·코스닥·미국) 일봉 2020~
관심: 최근 40봉 안에 5>40>20 상태가 있었음 & 지금 5·20·40 간격 ≤ 주가 5% & 최근 40봉 최대 간격의 절반 이하
매수: A 노란 선 돌파(2번+, 좌우5·최근250) · B 5>20>40 정배열로 바뀜 · A+B (두 신호가 5봉 안에 함께)
비교: 같은 매수 신호를 관심 조건 없이 · 큰 흐름(50>200) 상승/하락 나눠서
매도: 사다리 10→30→60 · 손절 4ATR · 최대 120봉 / 비용 시장별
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

G = {}


def _init(g):
    global G
    G = g


def sh(a, k=1):
    return np.r_[np.full(k, np.nan), a[:-k]]


def sim(o, l, c, atr, lad, sig, cost, warm=260):
    out, i, n = [], warm, len(c)
    while i < n - 1:
        if not sig[i] or not np.isfinite(atr[i]) or atr[i] <= 0:
            i += 1; continue
        ei, ep = i + 1, o[i + 1]
        stop, stage, j, xp = ep - 4 * atr[i], 0, ei, None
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
        out.append((i, (xp / ep - 1 - 2 * cost) * 100, j - ei))
        i = j + 1
    return out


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
    with np.errstate(invalid="ignore"):
        s5420 = nz((m[5] > m[40]) & (m[40] > m[20]))
        spread = (np.fmax(np.fmax(m[5], m[20]), m[40]) - np.fmin(np.fmin(m[5], m[20]), m[40])) / c
        smax = pd.Series(spread).rolling(40, min_periods=20).max().to_numpy()
        watch = (pd.Series(s5420.astype(float)).rolling(40, min_periods=1).max().to_numpy() > 0) & nz(spread <= 0.05) & nz(spread <= 0.5 * smax)
        w5 = pd.Series(watch.astype(float)).rolling(6, min_periods=1).max().to_numpy() > 0       # 신호 직전 5봉 안에 관심 상태
        al = nz((m[5] > m[20]) & (m[20] > m[40]))
        B = al & ~sh(al.astype(float)).astype(bool)
        dv, dt, _, _ = E.major_down_line(h, c, atr, 5, 250)
        A = nz((c > dv) & (pc <= sh(dv)) & (dt >= 2))
        reg = nz(m[50] > m[200])
    Ar = pd.Series(A.astype(float)).rolling(6, min_periods=1).max().to_numpy() > 0
    Br = pd.Series(B.astype(float)).rolling(6, min_periods=1).max().to_numpy() > 0
    AB = (A & Br) | (B & Ar)
    SIG = {"A 노란 선 돌파": A, "B 5>20>40 전환": B, "A+B 둘 다": AB}
    lad = [m[10], m[30], m[60]]
    rows = []
    for sn, s_ in SIG.items():
        for wn, wm in (("관심 종목", w5), ("관심 조건 없이", np.ones(len(c), bool))):
            for i, pct, bars in sim(o, l, c, atr, lad, s_ & wm, COST[mkt]):
                if t[i] < np.datetime64("2020-01-01"):
                    continue
                y = pd.Timestamp(t[i]).year
                rows.append(dict(시장=mkt, 종목=sym, 신호=sn, 관심=wn, 큰흐름="상승" if reg[i] else "하락", pct=pct, 보유=bars,
                                 기간="2020~21" if y <= 2021 else ("2022~23" if y <= 2023 else "2024~")))
    return rows


def main():
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 200)
    from config import ASSETS
    from strategy_lab import build_indicator_map
    ind = build_indicator_map()
    jobs = [(a["symbol"], a["market"]) for a in ASSETS if a["symbol"] in ind and a["market"] in ("KOSPI", "KOSDAQ", "US")]
    with Pool(max(1, (os.cpu_count() or 2) - 1), initializer=_init, initargs=({"ind": ind},)) as pool:
        D = pd.DataFrame([r for part in pool.imap_unordered(one, jobs, chunksize=4) for r in part])
    D.to_csv(ROOT / "research_out" / "squeeze.csv", index=False)
    print(f"종목 {D.종목.nunique()}개 · 거래 {len(D)}")

    def tab(g, keys):
        a = g.groupby(keys).agg(거래=("pct", "size"), 승률=("pct", lambda x: (x > 0).mean() * 100), 평균=("pct", "mean"), 중앙값=("pct", "median"), 보유일=("보유", "mean"))
        p = g.pivot_table(index=keys, columns="기간", values="pct", aggfunc="mean")
        return pd.concat([a, p], axis=1).round(2)

    print("\n▶ 전체 (3시장) — 1회 평균 %")
    print(tab(D, ["신호", "관심"]).to_string())
    print("\n▶ 큰 흐름 나눠서")
    print(tab(D, ["신호", "관심", "큰흐름"]).to_string())
    print("\n▶ 시장별 (관심 종목만)")
    print(tab(D[D.관심 == "관심 종목"], ["신호", "시장"]).to_string())


if __name__ == "__main__":
    main()
