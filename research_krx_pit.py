"""코스피 · 코스닥 '그 당시' 거래대금 순위로 일봉 규칙 검증 (야후 일봉 2018-06~, 2020~ 신호)
실행: python3 research_krx_pit.py kospi | kosdaq
유니버스: 매달 첫 거래일 최근 60거래일 거래대금 중앙값 순위 · 구간 코스피 1~50 · 51~150 · 151~300 · 1~150 / 코스닥 1~100 · 101~300 · 1~300 · 지금 사이트 종목
규칙: 노란 선 2번+ & 큰 흐름(기준) · A+B(노란 선 & 5>20>40 전환 5일 안 & 큰 흐름) · 강한 돌파(+거래량 3배) · 안랩형 · 안랩형+윗꼬리 있음
매도: 사다리 10-30-60 · 손절 4ATR · 최대 120일 · 비용 한쪽 0.25% · 하루 ±31% 넘는 날(권리 변동) 앞뒤 1년 제외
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
from research_kosdaq300 import sim  # noqa: E402

CFG = {"kospi": dict(dir="kospi_all", tiers={"1~50": (1, 50), "51~150": (51, 150), "151~300": (151, 300), "1~150": (1, 150)}, market="KOSPI"),
       "kosdaq": dict(dir="kosdaq_all", tiers={"1~100": (1, 100), "101~300": (101, 300), "1~300": (1, 300)}, market="KOSDAQ")}
G = {}


def _init(g):
    global G
    G = g


def one(args):
    code, d, rank, insite = args
    d = d.dropna(subset=["open", "high", "low", "close"]).reset_index(drop=True)
    if len(d) < 300:
        return []
    o, h, l, c, v = (d[k].to_numpy(float) for k in ("open", "high", "low", "close", "volume"))
    if (c <= 0).any() or (l <= 0).any():
        return []
    pc = sh(c)
    with np.errstate(invalid="ignore", divide="ignore"):
        bad = nz((np.abs(o / pc - 1) > 0.31) | (np.abs(c / pc - 1) > 0.31))
    near_bad = pd.Series(bad.astype(float)).rolling(260, min_periods=1).max().to_numpy() > 0
    atr, lines, ENT, F = build(o, h, l, c, v)
    cs = pd.Series(c)
    m = {w: cs.rolling(w).mean().to_numpy() for w in (5, 20, 40)}
    with np.errstate(invalid="ignore"):
        extra = nz((c - l) >= 0.75 * (h - l)) & nz(c >= 0.7 * pd.Series(h).rolling(250, min_periods=120).max().to_numpy())
        wick = nz((h - np.fmax(o, c)) > 0)
        al = nz((m[5] > m[20]) & (m[20] > m[40])); B = al & ~nz(sh(al.astype(float)))
    roll = lambda x: pd.Series(x.astype(float)).rolling(6, min_periods=1).max().to_numpy() > 0  # noqa: E731
    A = ENT["Y250 긴 노란 선"]
    reg = F["흐름"]["큰 흐름↑"]
    AB = ((A & roll(B)) | (B & roll(A))) & reg
    ahn = ENT["H20 20일 최고가"] & F["모임"]["모임 ≤4%"] & F["거래량"]["3배"] & extra
    R = {"기준: 노란 선 & 큰 흐름": A & reg, "A+B: 노란 선 & 5>20>40 & 큰 흐름": AB, "강한 돌파(+거래량 3배)": A & reg & F["거래량"]["3배"],
         "안랩형": ahn, "안랩형 + 윗꼬리 있음": ahn & wick}
    dates = d["date"].to_numpy()
    rk = rank.reindex(dates).to_numpy()
    rows = []
    for rn, rs in R.items():
        rs = rs & ~near_bad
        masks = {tn: nz((rk >= a) & (rk <= b)) for tn, (a, b) in G["tiers"].items()}
        if insite:
            masks["지금 사이트 종목"] = np.ones(len(c), bool)
        for tn, mk in masks.items():
            for i, pct in sim(o, h, l, c, atr, rs & mk, lines["lad"], bad):
                if dates[i] < "2020-01-01":
                    continue
                y = int(dates[i][:4])
                rows.append((code, rn, tn, dates[i], pct, "2020~21" if y <= 2021 else ("2022~23" if y <= 2023 else "2024~")))
    return rows


def main(mk):
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 200)
    cfg = CFG[mk]
    out = ROOT / "research_out" / cfg["dir"]
    D = pd.read_csv(out / "daily_2018.csv.gz")
    D["val"] = D.close * D.volume
    V = D.pivot_table(index="date", columns="code", values="val").sort_index()
    med = V.rolling(60, min_periods=40).median()
    mf = pd.Series(V.index).groupby(pd.Series(V.index).str[:7]).first().values
    Rk = med.loc[mf].rank(axis=1, ascending=False, method="first").reindex(V.index).ffill()
    from config import ASSETS
    site = {a["symbol"] for a in ASSETS if a["market"] == cfg["market"]}
    jobs = [(code, g.drop(columns=["code", "val"]), Rk[code], code in site) for code, g in D.groupby("code") if code in Rk.columns]
    print(f"{mk} 종목 {len(jobs)} · 사이트 종목 중 자료 있음 {sum(j[3] for j in jobs)}/{len(site)}", flush=True)
    with Pool(max(1, (os.cpu_count() or 2) - 1), initializer=_init, initargs=({"tiers": cfg["tiers"]},)) as pool:
        T = pd.DataFrame([r for part in pool.imap_unordered(one, jobs, chunksize=8) for r in part], columns=["종목", "규칙", "구간", "날짜", "pct", "기간"])
    T.to_csv(out / "pit_trades.csv", index=False)
    for rn in T.규칙.unique():
        rows = []
        for tn in list(cfg["tiers"]) + ["지금 사이트 종목"]:
            g = T[(T.규칙 == rn) & (T.구간 == tn)]
            if not len(g):
                continue
            r = dict(구간=tn, 해마다=round(len(g) / 6.97), 승률=(g.pct > 0).mean() * 100, 평균=g.pct.mean(), 중앙값=g.pct.median(),
                     큰거래1퍼뺀=g.pct.sort_values().iloc[: max(1, int(len(g) * 0.99))].mean())
            for p in ("2020~21", "2022~23", "2024~"):
                r[p] = g[g.기간 == p].pct.mean()
            rows.append(r)
        print(f"\n▶ {rn}"); print(pd.DataFrame(rows).round(2).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1])
