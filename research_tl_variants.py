"""일봉 노란 추세선 조건 바꾸기 — 코스피 · 코스닥 · 코인 (+ 미국) 종목별 매매 비교 (2020~).

선 설정: 스윙 폭 k = 3 · 5 · 10일 × 최대 길이 L = 120 · 250 · 500일
닿음: 딱 2번 · 2번+ · 3번+   거름망: 없음 · 종목 흐름 상승(50>200) · 흐름 상승 + 거래량 1.5배
매도: 연노랑 상승선 이탈 · 50일선 종가 이탈 — 손절 1.5ATR · 비용 사이트 매매 비용
비교 기준: 20일 최고가 돌파 + 흐름 상승 (같은 매도)
기간: 2020~21 · 2022~23 · 2024~ — 1회 평균 R (종목 표본이 지금 사이트 종목이라 절대값은 높게 나옴 → 방식끼리 비교)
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
import futures_engine.engine as E  # noqa: E402
from research_tl_coin_stock import base_arrays, sim_long, sh  # noqa: E402

TS = lambda s: int(pd.Timestamp(s, tz="UTC").timestamp())  # noqa: E731
G: dict = {}


def _init(g):
    global G
    G = g


def one(args):
    sym, mkt = args
    from backend.rotation import COST
    d = G["ind"][sym]
    if len(d) < 450:
        return []
    df = pd.DataFrame({"ts_utc": pd.to_datetime(d["date"]).to_numpy().astype("datetime64[s]").astype(np.int64), "open": d["open"].to_numpy(float),
                       "high": d["high"].to_numpy(float), "low": d["low"].to_numpy(float), "close": d["close"].to_numpy(float),
                       "volume": d["volume"].to_numpy(float)}).dropna(subset=["open", "high", "low", "close"]).reset_index(drop=True)
    o, h, l, c, atr, t = base_arrays(df)
    if (c <= 0).any():
        return []
    pc = sh(c)
    cs = pd.Series(c)
    up = (cs.rolling(50).mean() > cs.rolling(200).mean()).to_numpy()
    ma50x = np.nan_to_num((c < cs.rolling(50).mean().to_numpy()).astype(float)).astype(bool)
    v = df["volume"].to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        vok = np.nan_to_num(v / pd.Series(v).rolling(20, min_periods=10).mean().shift(1).to_numpy()) >= 1.5
        hh = pd.Series(h).rolling(20, min_periods=20).max().shift(1).to_numpy()
        hbrk = np.nan_to_num(((c > hh) & (pc <= sh(hh))).astype(float)).astype(bool)
    K = 2 * float(np.nanmax(h))
    rows = []

    def run(name, sig, exit_arr, exn):
        for ts_, r, ret in sim_long(o, l, c, atr, t, sig, 1.5, COST[mkt], exit_arr=exit_arr):
            if ts_ < TS("2020-01-01"):
                continue
            yr = pd.to_datetime(ts_, unit="s").year
            rows.append(dict(시장=mkt, 종목=sym, 방식=name, 매도=exn, 기간="2020~21" if yr <= 2021 else ("2022~23" if yr <= 2023 else "2024~"), R=r))

    for k, L in itertools.product((3, 5, 10), (120, 250, 500)):
        dv, dt, _, _ = E.major_down_line(h, c, atr, k, L)
        uv, _, _, _ = E.major_down_line(K - l, K - c, atr, k, L)
        uv = K - uv
        with np.errstate(invalid="ignore"):
            brk = np.nan_to_num(((c > dv) & (pc <= sh(dv))).astype(float)).astype(bool)
            upx = np.nan_to_num(((c < uv) & (pc >= sh(uv))).astype(float)).astype(bool)
        for (tn, tm), (fn, fm) in itertools.product((("딱2", dt == 2), ("2+", dt >= 2), ("3+", dt >= 3)),
                                                    (("없음", np.ones(len(c), bool)), ("흐름↑", up), ("흐름↑+거래량", up & vok))):
            for exn, ex in (("연노랑선", upx), ("50일선", ma50x)):
                run(f"k{k}·L{L}·{tn}·{fn}", brk & tm & fm, ex, exn)
        if k == 5 and L == 250:
            for exn, ex in (("연노랑선", upx), ("50일선", ma50x)):
                run("(기준) 20일 최고가·흐름↑", hbrk & up, ex, exn)
                run("(기준) 20일 최고가·흐름↑+거래량", hbrk & up & vok, ex, exn)
    return rows


def main():
    pd.set_option("display.width", 260); pd.set_option("display.max_rows", 300)
    from config import ASSETS
    from strategy_lab import build_indicator_map
    ind = build_indicator_map()
    jobs = [(a["symbol"], a["market"]) for a in ASSETS if a["symbol"] in ind]
    with Pool(max(1, (os.cpu_count() or 2) - 1), initializer=_init, initargs=({"ind": ind},)) as pool:
        D = pd.DataFrame([r for part in pool.imap_unordered(one, jobs, chunksize=3) for r in part])
    D.to_csv(ROOT / "research_out" / "tl_variants.csv", index=False)
    for m, g in D.groupby("시장", sort=False):
        a = g.groupby(["방식", "매도"]).agg(거래=("R", "size"), 평균R=("R", "mean"), 승률=("R", lambda x: (x > 0).mean() * 100))
        p = g.pivot_table(index=["방식", "매도"], columns="기간", values="R", aggfunc="mean")
        a = pd.concat([a, p.add_prefix("R_")], axis=1)
        a["세기간+"] = (p > 0).all(axis=1)
        base = a.loc[[i for i in a.index if i[0].startswith("(기준)")]]
        print(f"\n################ {m} ################\n▶ 기준")
        print(base.round(3).to_string())
        bmin = base[[c for c in base.columns if c.startswith("R_")]].min(axis=0)
        cand = a[~a.index.get_level_values(0).str.startswith("(기준)") & (a.거래 >= 80)]
        beat = cand[(cand[[f"R_{x}" for x in ("2020~21", "2022~23", "2024~")]] > base.loc[("(기준) 20일 최고가·흐름↑", "연노랑선"), [f"R_{x}" for x in ("2020~21", "2022~23", "2024~")]].values).all(axis=1)]
        print(f"▶ 세 기간 모두 기준(20일 최고가·흐름↑·연노랑선)보다 1회 평균이 좋은 노란 선 조건: {len(beat)}개 / {len(cand)} (거래 80회+)")
        print(beat.sort_values("평균R", ascending=False).head(12).round(3).to_string())
        print("▶ 1회 평균 상위 12 (거래 80회+)")
        print(cand.sort_values("평균R", ascending=False).head(12).round(3).to_string())
        # 요소별 평균
        g2 = cand.reset_index()
        g2["닿음"] = g2.방식.str.split("·").str[2]
        g2["거름망"] = g2.방식.str.split("·").str[3]
        g2["설정"] = g2.방식.str.split("·").str[:2].str.join("·")
        for key in ("닿음", "거름망", "매도", "설정"):
            print(f"  {key}별 1회 평균: " + " · ".join(f"{i} {v:+.2f}" for i, v in g2.groupby(key).평균R.mean().sort_values(ascending=False).items()))


if __name__ == "__main__":
    main()
