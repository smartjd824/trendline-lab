"""코인 📊 4시간봉 정배열 전략에 코스피 새 ⭐(강한 돌파)가 통하는지 — 바이낸스 1시간봉 → 4시간봉, 2018-06~
대상: 비트코인·리플(지금 알림) + 상위 10개 · 매도 장세 바꾸기(BTC 일봉 50선) · 비용 한쪽 0.1%
⭐: 4시간봉 RSI14 > 66 & 1년 고점(일봉) 18% 안 & 종가가 4시간봉 60선보다 2.8ATR 위 · ⭐⭐: ⭐ + (BTC 20일 +3% 또는 그 코인 일봉 60선 상승 전환)
기간: 2019~2022 / 2023~
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import research_ma_cross as M  # noqa: E402
from research_ma_cross_exit_cmp import sim  # noqa: E402
from research_delta import fetch, to4h  # noqa: E402
from research_rsi_5m import rsi  # noqa: E402

COINS = ["BTC", "XRP", "ETH", "BNB", "SOL", "ADA", "LINK", "AVAX", "TRX", "LTC"]
LADX, FOURX = (4.0, None, 0, False), (3.0, 2.0, 1 / 3, True)
TMP = ROOT / "research_out" / "coin4h_tmp"


def main():
    pd.set_option("display.width", 230)
    TMP.mkdir(parents=True, exist_ok=True)
    raw = {s: fetch(s + "USDT") for s in COINS}
    btc_d = raw["BTC"].assign(d=raw["BTC"].ts_utc // 86400).groupby("d").close.last()
    b20 = (btc_d.pct_change(20) * 100).shift(1)
    btc4 = to4h(raw["BTC"]).set_index("ts_utc").close
    rows = []
    for s in COINS:
        f = TMP / f"{s}.csv"
        to4h(raw[s]).to_csv(f, index=False)
        F = M.prep(f, None if s == "BTC" else btc4)
        o, h, l, c, atr, t, m = F["o"], F["h"], F["l"], F["c"], F["atr"], F["t"], F["m"]
        with np.errstate(invalid="ignore"):
            sig = F["ev"] & np.nan_to_num(((c > F["ma200"]) & (F["macd"] > 0) & (F["macd"] > F["sg"])).astype(float)).astype(bool)
        r14 = rsi(c, 14)
        dd = raw[s].assign(d=raw[s].ts_utc // 86400).groupby("d").agg(close=("close", "last"), high=("high", "max"))
        hi = ((dd.close / dd.high.rolling(250, min_periods=120).max() - 1) * 100).shift(1)
        dm60 = dd.close.rolling(60).mean(); s60 = dm60 / dm60.shift(5) - 1
        d60t = ((s60 > 0) & (s60 < 0).rolling(21, min_periods=1).max().astype(bool)).shift(1)
        key = pd.Series(t // 86400)
        hi_a, d60_a, b20_a = key.map(hi).to_numpy(), key.map(d60t).fillna(False).to_numpy(bool), key.map(b20).to_numpy()
        with np.errstate(invalid="ignore"):
            star = np.nan_to_num(((r14 > 65.9) & (hi_a > -18.3) & ((c - m[60]) / atr > 2.78)).astype(float)).astype(bool)
        star2 = star & (np.nan_to_num(b20_a >= 3.01).astype(bool) | d60_a)
        up, lad = F["btc50"], [m[10], m[30], m[60]]
        for s_, X in ((sig & up, LADX), (sig & ~up, FOURX)):
            for i, pct, *_ in sim(o, h, l, c, atr, lad, s_, *X, warm=300):
                rows.append(dict(코인=s, pct=pct, 별=bool(star[i]), 별2=bool(star2[i]), 기간="2019~22" if t[i] < pd.Timestamp("2023-01-01").timestamp() else "2023~"))
    T = pd.DataFrame(rows)
    ex = lambda x: x.sort_values().iloc[: max(1, int(len(x) * 0.99))].mean() if len(x) else np.nan  # noqa: E731
    out = []
    for grp, g in (("비트코인·리플 (지금 알림)", T[T.코인.isin(["BTC", "XRP"])]), ("상위 10개", T)):
        for lab, m_ in (("전체", np.ones(len(g), bool)), ("⭐", g.별.to_numpy()), ("⭐⭐", g.별2.to_numpy()), ("표시 없음", ~g.별.to_numpy())):
            x = g[m_]
            out.append(dict(대상=grp, 구분=lab, 거래=len(x), 승률=(x.pct > 0).mean() * 100 if len(x) else np.nan, 평균=x.pct.mean(), 큰거래뺀=ex(x.pct),
                            **{p: x[x.기간 == p].pct.mean() for p in ("2019~22", "2023~")}))
    print(pd.DataFrame(out).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
