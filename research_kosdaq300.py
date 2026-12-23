"""코스닥 전체(1,759종목, 야후 일봉 2018-06~)에서 '그 당시' 거래대금 순위로 🚀 강한 돌파 · 안랩형 다시 시험
유니버스: 매달 첫 거래일, 최근 60거래일 하루 거래대금(종가×거래량) 중앙값 순위 (40일 이상 거래) → 그 달 신호는 그 순위로만 인정
구간: 1~100 · 101~300 · 301~600 · 1~300(제안) · 지금 사이트 80종목(비교)
분할·증자: 하루 시가·종가가 전날 종가 대비 ±31% 넘게 움직인 날(코스닥 한도 30% 초과) = 권리 변동 → 그날 앞뒤 신호·거래 제외
규칙: 강한 돌파 = 노란 선(250일 2번+) 돌파 & 50>200 & 거래량 3배 · 안랩형 = 20일 최고가 & 모임 4% & 거래량 3배 & 고가 마감 & 1년 고점 30% 안
매도: 사다리 10-30-60 · 손절 4ATR · 최대 120봉 · 비용 한쪽 0.25%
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

OUT = ROOT / "research_out" / "kosdaq_all"
TIERS = {"1~100": (1, 100), "101~300": (101, 300), "301~600": (301, 600), "1~300": (1, 300)}


def sim(o, h, l, c, atr, sig, lad, bad, cost=0.0025, warm=260):
    out, i, n = [], warm, len(c)
    while i < n - 1:
        if not sig[i] or not np.isfinite(atr[i]) or atr[i] <= 0:
            i += 1; continue
        ei, ep = i + 1, o[i + 1]
        stop, stage, j, xp, broken = ep - 4 * atr[i], 0, ei, None, False
        while j < n:
            if bad[j]:
                broken = True; break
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
        if broken:
            i = j + 1; continue
        if xp is None:
            xp, j = c[-1], n - 1
        out.append((i, (xp / ep - 1 - 2 * cost) * 100))
        i = j + 1
    return out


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
    near_bad = pd.Series(bad.astype(float)).rolling(260, min_periods=1).max().to_numpy() > 0      # 1년 안에 권리 변동 → 지표가 틀어짐
    atr, lines, ENT, F = build(o, h, l, c, v)
    with np.errstate(invalid="ignore"):
        extra = nz((c - l) >= 0.75 * (h - l)) & nz(c >= 0.7 * pd.Series(h).rolling(250, min_periods=120).max().to_numpy())
    R = {"강한 돌파": ENT["Y250 긴 노란 선"] & F["흐름"]["큰 흐름↑"] & F["거래량"]["3배"],
         "안랩형": ENT["H20 20일 최고가"] & F["모임"]["모임 ≤4%"] & F["거래량"]["3배"] & extra}
    dates = d["date"].to_numpy()
    rk = rank.reindex(dates).to_numpy()
    rows = []
    for rn, rs in R.items():
        rs = rs & ~near_bad
        masks = {tn: nz((rk >= a) & (rk <= b)) for tn, (a, b) in TIERS.items()}
        if insite:
            masks["사이트 80"] = np.ones(len(c), bool)
        for tn, m in masks.items():
            for i, pct in sim(o, h, l, c, atr, rs & m, lines["lad"], bad):
                if dates[i] < "2020-01-01":
                    continue
                y = int(dates[i][:4])
                rows.append((code, rn, tn, dates[i], pct, "2020~21" if y <= 2021 else ("2022~23" if y <= 2023 else "2024~"), rk[i]))
    return rows


def main():
    pd.set_option("display.width", 250)
    D = pd.read_csv(OUT / "daily_2018.csv.gz")
    D["val"] = D.close * D.volume
    V = D.pivot_table(index="date", columns="code", values="val").sort_index()
    med = V.rolling(60, min_periods=40).median()
    month_first = pd.Series(V.index).groupby(pd.Series(V.index).str[:7]).first().values
    R = med.loc[month_first].rank(axis=1, ascending=False, method="first")
    R = R.reindex(V.index).ffill()                                      # 그 달 내내 월초 순위
    from config import ASSETS
    site = {a["symbol"] for a in ASSETS if a["market"] == "KOSDAQ"}
    jobs = [(code, g.drop(columns=["code", "val"]), R[code], code in site) for code, g in D.groupby("code") if code in R.columns]
    print(f"종목 {len(jobs)} · 사이트 80 중 자료 있음 {sum(j[3] for j in jobs)}", flush=True)
    with Pool(max(1, (os.cpu_count() or 2) - 1)) as pool:
        T = pd.DataFrame([r for part in pool.imap_unordered(one, jobs, chunksize=8) for r in part],
                         columns=["종목", "규칙", "구간", "날짜", "pct", "기간", "순위"])
    T.to_csv(OUT / "kosdaq300_trades.csv", index=False)
    for rn in ("강한 돌파", "안랩형"):
        out = []
        for tn in ("1~100", "101~300", "301~600", "1~300", "사이트 80"):
            g = T[(T.규칙 == rn) & (T.구간 == tn)]
            if not len(g):
                continue
            r = dict(구간=tn, 거래=len(g), 해마다=round(len(g) / 6.97), 종목수=g.종목.nunique(), 승률=(g.pct > 0).mean() * 100, 평균=g.pct.mean(),
                     중앙값=g.pct.median(), 큰거래1퍼뺀=g.pct.sort_values().iloc[: max(1, int(len(g) * 0.99))].mean(), 평균손실=g.pct[g.pct <= 0].mean())
            for p in ("2020~21", "2022~23", "2024~"):
                r[p] = g[g.기간 == p].pct.mean()
            out.append(r)
        print(f"\n▶ {rn} — 그 당시 거래대금 순위 구간별")
        print(pd.DataFrame(out).round(2).to_string(index=False))
    a = T[(T.종목 == "053800.KQ") & (T.날짜 >= "2026-09-01")]
    print("\n안랩 2026-09~ :", a[["규칙", "구간", "날짜", "pct", "순위"]].round(1).to_string(index=False))


if __name__ == "__main__":
    main()
