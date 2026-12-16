"""노란 추세선 전략을 코인·주식에 — 롱.

A. 코인 상위 5개 1시간봉 (바이낸스 1분봉 → 1시간봉, 2023-01~2026-11)
   매수: 고점 3번+ 닿은 노란 하락선(k12·L480) 종가 돌파 [+ 일봉 큰 흐름 상승(50>200)] · 매도: 사다리 10-30-60 · 비상 손절 4ATR
   비용 한쪽 0.1% / 0.04% · 해마다 2023 · 2024 · 2025 · 2026
B. 일봉 (사이트 종목: 코인 · 코스피 · 코스닥 · 미국, 2019~)
   매수: 고점 2번+ 닿은 일봉 노란 하락선(k5·L250) 종가 돌파 [+ 종목 큰 흐름 상승 / + 지수 큰 흐름도 상승 / + 거래량 ≥ 20일 평균 1.5배]
   매도: 연노랑 상승선 이탈 · 손절 1.5ATR · 비교: 20일 최고가 돌파(같은 매도)
   비용: 사이트 매매 비용(시장별) · 기간 2020~21 · 2022~23 · 2024~
성과: R(1.5ATR) 1회 평균 · 승률 · 기간별 합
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

TS = lambda s: int(pd.Timestamp(s, tz="UTC").timestamp())  # noqa: E731


def sh(a, k=1):
    return np.r_[np.full(k, np.nan), a[:-k]]


def base_arrays(df):
    o, h, l, c = (df[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    pc = sh(c)
    tr = np.fmax(np.fmax(h - l, np.abs(h - pc)), np.abs(l - pc))
    atr = pd.Series(tr).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean().to_numpy()
    return o, h, l, c, atr, df["ts_utc"].to_numpy(np.int64)


def sim_long(o, l, c, atr, t, sig, stop_mult, cost, ladder=None, exit_arr=None, warm=260):
    n = len(c)
    out, nxt = [], warm
    for i in np.flatnonzero(sig[:-1]):
        if i < nxt or not np.isfinite(atr[i]) or atr[i] <= 0:
            continue
        ei, ep, a = i + 1, o[i + 1], atr[i]
        stop, stage = ep - stop_mult * a, 0
        j, xp = ei, None
        while j < n:
            if j > ei and o[j] <= stop:
                xp = o[j]; break
            if l[j] <= stop:
                xp = stop; break
            if j + 1 < n:
                if ladder is not None:
                    st = 0
                    while st + 1 < len(ladder) and ladder[st][j] >= ladder[st + 1][j]:
                        st += 1
                    stage = max(stage, st)
                    if np.isfinite(ladder[stage][j]) and c[j] < ladder[stage][j]:
                        xp = o[j + 1]; j += 1; break
                elif exit_arr is not None and exit_arr[j]:
                    xp = o[j + 1]; j += 1; break
            j += 1
        if xp is None:
            xp, j = c[-1], n - 1
        ret = xp / ep - 1 - 2 * cost
        out.append((int(t[ei]), ret * ep / (1.5 * a), ret * 100))
        nxt = j
    return out


def yellow(h, l, c, atr, k, L):
    dv, dt, _, _ = E.major_down_line(h, c, atr, k, L)
    K = 2 * float(np.nanmax(h))
    uv, _, _, _ = E.major_down_line(K - l, K - c, atr, k, L)
    uv = K - uv
    pc = sh(c)
    with np.errstate(invalid="ignore"):
        brk = np.nan_to_num(((c > dv) & (pc <= sh(dv))).astype(float)).astype(bool)
        upx = np.nan_to_num(((c < uv) & (pc >= sh(uv))).astype(float)).astype(bool)
    return brk, dt, upx


# ------------------------------------------------------------------ A. 코인 1시간봉
def coin_hour(sym):
    from research_1m_strategies import load_coin
    d1m = load_coin(sym)
    g = d1m.assign(k=(d1m.ts_utc // 3600) * 3600).groupby("k")
    df = pd.DataFrame({"ts_utc": g.ts_utc.first().index.astype(np.int64), "open": g.open.first().to_numpy(), "high": g.high.max().to_numpy(),
                       "low": g.low.min().to_numpy(), "close": g.close.last().to_numpy()})
    df = df[df.ts_utc < TS("2026-12-01")].reset_index(drop=True)
    o, h, l, c, atr, t = base_arrays(df)
    brk, dt, _ = yellow(h, l, c, atr, 12, 480)
    day = pd.Series(c).groupby(t // 86400).last()
    up_d = (day.rolling(50).mean() > day.rolling(200).mean()).shift(1)      # 전날까지 완성된 일봉
    up = pd.Series(t // 86400).map(up_d).fillna(False).to_numpy().astype(bool)
    lad = [pd.Series(c).rolling(w, min_periods=w).mean().to_numpy() for w in (10, 30, 60)]
    rows = []
    for vn, sig in (("노란 선 3번+ (거름망 없음)", brk & (dt >= 3)), ("노란 선 3번+ · 큰 흐름 상승", brk & (dt >= 3) & up),
                    ("노란 선 2번+ · 큰 흐름 상승", brk & (dt >= 2) & up)):
        for cn, cost in (("0.1%", 0.001), ("0.04%", 0.0004)):
            tr = sim_long(o, l, c, atr, t, sig, 4.0, cost, ladder=lad, warm=1000)
            for ts_, r, ret in tr:
                rows.append(dict(종목=sym[:3], 방식=vn, 비용=cn, 해=pd.to_datetime(ts_, unit="s").year, R=r, 수익률=ret))
    return rows


# ------------------------------------------------------------------ B. 일봉 (사이트 종목)
G: dict = {}


def _init(g):
    global G
    G = g


def daily_one(args):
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
    brk, dt, upx = yellow(h, l, c, atr, 5, 250)
    cs = pd.Series(c)
    up = (cs.rolling(50).mean() > cs.rolling(200).mean()).to_numpy()
    iup = G["idx_up"][mkt]
    dates = pd.to_datetime(d["date"]).dt.strftime("%Y-%m-%d").to_numpy()[: len(c)]
    idx_up = pd.Series(dates).map(iup).fillna(False).to_numpy().astype(bool)
    v = df["volume"].to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        vol_ok = np.nan_to_num(v / pd.Series(v).rolling(20, min_periods=10).mean().shift(1).to_numpy()) >= 1.5
    hh = pd.Series(h).rolling(20, min_periods=20).max().shift(1).to_numpy()
    with np.errstate(invalid="ignore"):
        hh_brk = np.nan_to_num(((c > hh) & (sh(c) <= sh(hh))).astype(float)).astype(bool)
    y2 = brk & (dt >= 2)
    V = {"노란 선 2번+ (거름망 없음)": y2, "노란 선 2번+ · 종목 큰 흐름 상승": y2 & up, "노란 선 2번+ · 종목+지수 흐름 상승": y2 & up & idx_up,
         "노란 선 2번+ · 종목 흐름 상승 · 거래량 1.5배": y2 & up & vol_ok, "(비교) 20일 최고가 돌파 · 종목 흐름 상승": hh_brk & up}
    rows = []
    for vn, sig in V.items():
        if mkt == "CRYPTO" and "거래량" in vn:
            pass
        for ts_, r, ret in sim_long(o, l, c, atr, t, sig, 1.5, COST[mkt], exit_arr=upx):
            if ts_ < TS("2020-01-01"):
                continue
            yr = pd.to_datetime(ts_, unit="s").year
            per = "2020~21" if yr <= 2021 else ("2022~23" if yr <= 2023 else "2024~")
            rows.append(dict(시장=mkt, 종목=sym, 방식=vn, 기간=per, R=r, 수익률=ret))
    return rows


def main():
    pd.set_option("display.width", 260); pd.set_option("display.max_rows", 200)
    # A
    with Pool(5) as pool:
        A = pd.DataFrame([r for part in pool.map(coin_hour, ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "BNBUSDT"]) for r in part])
    A.to_csv(ROOT / "research_out" / "tl_coin_hour.csv", index=False)
    print("################ A. 코인 상위 5개 1시간봉 (2023~2026) — 노란 선 돌파 · 사다리 매도 ################")
    a = A.groupby(["방식", "비용"]).agg(거래=("R", "size"), 승률=("R", lambda x: (x > 0).mean() * 100), 평균R=("R", "mean"), 합R=("R", "sum"),
                                     평균수익률=("수익률", "mean"))
    yr = A.pivot_table(index=["방식", "비용"], columns="해", values="R", aggfunc="sum")
    print(pd.concat([a, yr], axis=1).round(2).to_string())
    print("  종목별 합 R (0.04%):")
    print(A[A.비용 == "0.04%"].pivot_table(index="방식", columns="종목", values="R", aggfunc="sum").round(1).to_string())
    # B
    from config import ASSETS
    from strategy_lab import REGIME_INDEX, build_indicator_map
    ind = build_indicator_map()
    idx_up = {}
    for m, isym in REGIME_INDEX.items():
        x = ind[isym]
        cc = pd.Series(x["close"].to_numpy(float), index=pd.to_datetime(x["date"]).dt.strftime("%Y-%m-%d"))
        idx_up[m] = (cc.rolling(50).mean() > cc.rolling(200).mean()).to_dict()
    jobs = [(a_["symbol"], a_["market"]) for a_ in ASSETS if a_["symbol"] in ind]
    with Pool(max(1, (os.cpu_count() or 2) - 1), initializer=_init, initargs=({"ind": ind, "idx_up": idx_up},)) as pool:
        B = pd.DataFrame([r for part in pool.imap_unordered(daily_one, jobs, chunksize=4) for r in part])
    B.to_csv(ROOT / "research_out" / "tl_stock_daily.csv", index=False)
    print("\n################ B. 일봉 (사이트 종목, 2020~) — 연노랑 상승선 이탈 매도 ################")
    for m, g in B.groupby("시장", sort=False):
        s = g.groupby("방식").agg(종목수=("종목", "nunique"), 거래=("R", "size"), 승률=("R", lambda x: (x > 0).mean() * 100), 평균R=("R", "mean"),
                                평균수익률=("수익률", "mean"))
        p = g.pivot_table(index="방식", columns="기간", values="R", aggfunc="mean")
        s = pd.concat([s, p.add_prefix("1회R_")], axis=1)
        s["세기간+"] = (p > 0).all(axis=1)
        print(f"\n▶ {m}\n" + s.round(3).to_string())


if __name__ == "__main__":
    main()
