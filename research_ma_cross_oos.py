"""4시간봉 정배열 전략 — 만들 때 안 본 기간(2019~2023 중반)으로 검증 · 바이낸스 BTC · SOL(2020-08 상장)
규칙은 그대로(바꾸지 않음): 5>60>40 → 5>40>60 + 200선 위 + MACD 0선·시그널 위 → 다음 봉 시가
매도: 사다리(손4) · 1/3+본전(손3) · 장세 바꾸기(BTC 일봉 50선 위면 사다리, 아래면 1/3) · 최대 240봉 · 비용 한쪽 0.1%
"""
from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import research_ma_cross as M  # noqa: E402
from research_coin_combo_1h import comp, mdd  # noqa: E402
from research_ma_cross_exit_cmp import sim  # noqa: E402

API = "https://data-api.binance.vision/api/v3/klines"
OUT = ROOT / "research_out" / "h4_old"
END = int(pd.Timestamp("2023-07-01", tz="UTC").timestamp() * 1000)


def fetch(sym):
    f = OUT / f"{sym}.csv"
    if f.exists():
        return pd.read_csv(f)
    rows, start = [], int(pd.Timestamp("2018-06-01", tz="UTC").timestamp() * 1000)
    with httpx.Client(timeout=30) as cl:
        while start < END:
            k = cl.get(API, params=dict(symbol=sym, interval="4h", limit=1000, startTime=start, endTime=END)).json()
            if not k:
                break
            rows += k
            start = k[-1][0] + 1
            if len(k) < 1000:
                break
    d = pd.DataFrame(rows).iloc[:, :6].astype(float)
    d.columns = ["ms", "open", "high", "low", "close", "volume"]
    d["ts_utc"] = (d.ms // 1000).astype(np.int64)
    OUT.mkdir(parents=True, exist_ok=True)
    d.drop(columns="ms").to_csv(f, index=False)
    return pd.read_csv(f)


def main():
    pd.set_option("display.width", 250)
    data = {s: fetch(s + "USDT") for s in ("BTC", "SOL")}
    for s, d in data.items():
        print(s, len(d), "봉", f"{pd.to_datetime(d.ts_utc.iat[0], unit='s'):%Y-%m}~{pd.to_datetime(d.ts_utc.iat[-1], unit='s'):%Y-%m}", flush=True)
    btc = data["BTC"].set_index("ts_utc").close
    rows, bh = [], {}
    for coin in ("BTC", "SOL"):
        F = M.prep(OUT / f"{coin}USDT.csv", None if coin == "BTC" else btc)
        o, h, l, c, atr, t, m = F["o"], F["h"], F["l"], F["c"], F["atr"], F["t"], F["m"]
        with np.errstate(invalid="ignore"):
            sig = F["ev"] & np.nan_to_num(((c > F["ma200"]) & (F["macd"] > 0) & (F["macd"] > F["sg"])).astype(float)).astype(bool)
        up = F["btc50"]
        lad = [m[10], m[30], m[60]]
        warm = 300                                          # 4시간봉 200선 + 여유 (자료가 짧은 SOL 때문에)
        LADX, FOURX = (4.0, None, 0, False), (3.0, 2.0, 1 / 3, True)
        V = {"사다리": [(sig, LADX)], "1/3+본전": [(sig, FOURX)], "장세 바꾸기": [(sig & up, LADX), (sig & ~up, FOURX)]}
        for vn, parts in V.items():
            for s_, X in parts:
                for ei, pct, bars, why, _ in sim(o, h, l, c, atr, lad, s_, *X, warm=warm):
                    rows.append(dict(코인=coin, 매도=vn, ts=int(t[ei]), 해=pd.to_datetime(t[ei], unit="s").year, pct=pct))
        bh[coin] = dict(전체=(c[-1] / c[warm] - 1) * 100, 낙폭=float((c[warm:] / np.maximum.accumulate(c[warm:]) - 1).min() * 100),
                        시작=f"{pd.to_datetime(t[warm], unit='s'):%Y-%m}")
    D = pd.DataFrame(rows)
    out = []
    for (coin, vn), g in D.groupby(["코인", "매도"], sort=False):
        g = g.sort_values("ts"); p = g.pct.to_numpy()
        rec = dict(코인=coin, 매도=vn, 거래=len(p), 승률=(p > 0).mean() * 100, 평균이익=p[p > 0].mean(), 평균손실=p[p <= 0].mean(),
                   전체=comp(p), 큰거래2개빼면=comp(np.sort(p)[:-2]), 낙폭=mdd(p))
        for y in sorted(D.해.unique()):
            rec[str(y)] = comp(g[g.해 == y].pct)
        out.append(rec)
    print(pd.DataFrame(out).round(1).to_string(index=False))
    for k, v in bh.items():
        print(f"그냥 보유 {k}: {v['시작']}~2023-06 {v['전체']:+.0f}% · 최대 낙폭 {v['낙폭']:.0f}%")


if __name__ == "__main__":
    main()
