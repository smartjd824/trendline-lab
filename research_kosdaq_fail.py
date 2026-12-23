"""코스닥 🚀 강한 돌파 · 안랩형 — 성공 vs 실패 신호의 차이 찾기 (그 당시 거래대금 상위 600, 2020~)
찾기: 2020~2023 신호 · 확인: 2024~2026 신호 (찾을 때 안 씀)
특징(신호 당일): 순위 · 거래대금 · 거래량배수 · 당일 상승률 · 시가 갭 · 윗꼬리 · 20/60/200선 거리(ATR) · 1년 고점 거리 · 20/60일 상승률
               · 20/60/200선 기울기 · 모임(5·20·40 간격) · RSI · ATR% · 지수 20일 상승률 · 지수 50>200 · 같은 날 신호 수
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
from research_kosdaq300 import sim, OUT  # noqa: E402

G = {}


def _init(g):
    global G
    G = g


def one(args):
    code, d, rank = args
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
    m = {w: cs.rolling(w).mean().to_numpy() for w in (5, 20, 40, 60, 200)}
    with np.errstate(invalid="ignore", divide="ignore"):
        extra = nz((c - l) >= 0.75 * (h - l)) & nz(c >= 0.7 * pd.Series(h).rolling(250, min_periods=120).max().to_numpy())
        dd = cs.diff(); g = dd.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean(); ls = (-dd).clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
        rsi = (100 - 100 / (1 + g / ls)).to_numpy()
        volr = v / pd.Series(v).rolling(20, min_periods=10).mean().shift(1).to_numpy()
        sp = (np.fmax(np.fmax(m[5], m[20]), m[40]) - np.fmin(np.fmin(m[5], m[20]), m[40])) / c
        hi1y = pd.Series(h).rolling(250, min_periods=120).max().to_numpy()
        val20 = pd.Series(c * v).rolling(60, min_periods=40).median().to_numpy()
    R = {"강한 돌파": ENT["Y250 긴 노란 선"] & F["흐름"]["큰 흐름↑"] & F["거래량"]["3배"],
         "안랩형": ENT["H20 20일 최고가"] & F["모임"]["모임 ≤4%"] & F["거래량"]["3배"] & extra}
    dates = d["date"].to_numpy()
    rk = rank.reindex(dates).to_numpy()
    idx = G["idx"].reindex(pd.to_datetime(dates)).ffill().to_numpy()
    i20 = pd.Series(idx).pct_change(20).to_numpy() * 100
    ireg = nz(pd.Series(idx).rolling(50).mean().to_numpy() > pd.Series(idx).rolling(200).mean().to_numpy())
    rows = []
    for rn, rs in R.items():
        rs = rs & ~near_bad & nz(rk <= 600)
        for i, pct in sim(o, h, l, c, atr, rs, lines["lad"], bad):
            if dates[i] < "2020-01-01":
                continue
            a = atr[i]
            rows.append(dict(종목=code, 규칙=rn, 날짜=dates[i], pct=pct, 순위=rk[i], 거래대금억=val20[i] / 1e8, 거래량배수=volr[i],
                             당일상승률=(c[i] / pc[i] - 1) * 100, 시가갭=(o[i] / pc[i] - 1) * 100, 윗꼬리=(h[i] - max(o[i], c[i])) / max(h[i] - l[i], 1e-9),
                             거리20=(c[i] - m[20][i]) / a, 거리60=(c[i] - m[60][i]) / a, 거리200=(c[i] - m[200][i]) / a,
                             고점거리=(c[i] / hi1y[i] - 1) * 100, 상승20일=(c[i] / c[i - 20] - 1) * 100, 상승60일=(c[i] / c[i - 60] - 1) * 100,
                             기울기20=(m[20][i] / m[20][i - 5] - 1) * 100, 기울기60=(m[60][i] / m[60][i - 5] - 1) * 100, 기울기200=(m[200][i] / m[200][i - 10] - 1) * 100,
                             모임=sp[i - 1] * 100, RSI=rsi[i], ATR퍼=a / c[i] * 100, 지수20일=i20[i], 지수흐름=int(ireg[i])))
    return rows


def main():
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 300)
    import yfinance as yf
    y = yf.download("^KQ11", start="2017-01-01", interval="1d", progress=False, auto_adjust=False)
    y.columns = [q[0] if isinstance(q, tuple) else q for q in y.columns]
    idx = pd.Series(y.Close.to_numpy(float), index=y.index.tz_localize(None) if y.index.tz is not None else y.index)
    D = pd.read_csv(OUT / "daily_2018.csv.gz")
    D["val"] = D.close * D.volume
    V = D.pivot_table(index="date", columns="code", values="val").sort_index()
    med = V.rolling(60, min_periods=40).median()
    mf = pd.Series(V.index).groupby(pd.Series(V.index).str[:7]).first().values
    Rk = med.loc[mf].rank(axis=1, ascending=False, method="first").reindex(V.index).ffill()
    jobs = [(code, g.drop(columns=["code", "val"]), Rk[code]) for code, g in D.groupby("code") if code in Rk.columns]
    with Pool(max(1, (os.cpu_count() or 2) - 1), initializer=_init, initargs=({"idx": idx},)) as pool:
        T = pd.DataFrame([r for part in pool.imap_unordered(one, jobs, chunksize=8) for r in part])
    T["같은날신호"] = T.groupby(["규칙", "날짜"]).pct.transform("size")
    T.to_csv(OUT / "kosdaq_fail_feats.csv", index=False)
    feats = [c for c in T.columns if c not in ("종목", "규칙", "날짜", "pct")]
    T["찾기"] = T.날짜 < "2024-01-01"
    for rn, g in T.groupby("규칙"):
        tr, te = g[g.찾기], g[~g.찾기]
        print(f"\n################ {rn} — 찾기(2020~23) {len(tr)}번 평균 {tr.pct.mean():+.2f}% · 확인(2024~) {len(te)}번 평균 {te.pct.mean():+.2f}%")
        out = []
        for f in feats:
            x = tr[[f, "pct"]].dropna()
            if x[f].nunique() < 3:
                continue
            q = pd.qcut(x[f].rank(method="first"), 5, labels=False)
            mq = x.groupby(q).pct.mean()
            wq = x.groupby(q).pct.apply(lambda s: (s > 0).mean() * 100)
            edges = x.groupby(q)[f].agg(["min", "max"])
            # 확인 기간에 같은 경계로
            xt = te[[f, "pct"]].dropna()
            cut = [edges["max"].iloc[k] for k in range(4)]
            qt = np.digitize(xt[f], cut, right=True)
            mt = xt.groupby(qt).pct.mean()
            succ, fail = x[x.pct > 0][f].median(), x[x.pct <= 0][f].median()
            out.append(dict(특징=f, 성공_중앙값=succ, 실패_중앙값=fail, **{f"찾기Q{k + 1}": mq.get(k, np.nan) for k in range(5)},
                            **{f"확인Q{k + 1}": mt.get(k, np.nan) for k in range(5)},
                            차이=mq.get(4, np.nan) - mq.get(0, np.nan), 경계=" | ".join(f"{e:.3g}" for e in cut)))
        O = pd.DataFrame(out)
        O["|차이|"] = O.차이.abs()
        print(O.sort_values("|차이|", ascending=False).drop(columns="|차이|").round(2).to_string(index=False))


if __name__ == "__main__":
    main()
