"""코인별 (기본 리플 · 체인링크, 인자로 바꿈 · 비트코인 참고) — 1시간봉 노란 선 전략(지금 알림) vs 4시간봉 정배열 전략 · 바이낸스 2018-06~
기간: 2019~2022 (두 전략 모두 만들 때 안 본 기간) / 2023~2026 (만들 때 쓴 기간)
1시간봉 노란 선: 노란 선 3번+ 돌파 + 200선 위 + MACD 0선·시그널 위 · 매도 장세 바꾸기(BTC 일봉 50선)
4시간봉 정배열: 5>60>40 → 5>40>60 + 200선 위 + MACD 0선·시그널 위 · 매도 장세 바꾸기 / 사다리 / 1/3+본전
비용 한쪽 0.1% · 최대 240봉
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
import futures_engine.engine as E  # noqa: E402
import research_ma_cross as M  # noqa: E402
from research_coin_combo_1h import comp, mdd  # noqa: E402
from research_coin_improve import daily_flags  # noqa: E402
from research_ma_cross_exit_cmp import sim  # noqa: E402

API = "https://data-api.binance.vision/api/v3/klines"
OUT = ROOT / "research_out" / "full1h"
LADX, FOURX = (4.0, None, 0, False), (3.0, 2.0, 1 / 3, True)
PER = {"2019~2022": ("2019-01-01", "2023-01-01"), "2023~2026": ("2023-01-01", "2027-01-01")}


def fetch(sym):
    f = OUT / f"{sym}.csv"
    if f.exists() and time.time() - f.stat().st_mtime < 86400:
        return pd.read_csv(f)
    rows, start = [], int(pd.Timestamp("2018-06-01", tz="UTC").timestamp() * 1000)
    end = int(time.time() * 1000)
    with httpx.Client(timeout=30) as cl:
        while start < end:
            k = cl.get(API, params=dict(symbol=sym, interval="1h", limit=1000, startTime=start)).json()
            if not k:
                break
            rows += [x for x in k if x[6] < end]
            start = k[-1][0] + 1
            if len(k) < 1000:
                break
    d = pd.DataFrame(rows).iloc[:, :6].astype(float)
    d.columns = ["ms", "open", "high", "low", "close", "volume"]
    d["ts_utc"] = (d.ms // 1000).astype(np.int64)
    OUT.mkdir(parents=True, exist_ok=True)
    d.drop(columns="ms").drop_duplicates("ts_utc").to_csv(f, index=False)
    return pd.read_csv(f)


def to4h(d, f):
    g = d.assign(b=(d.ts_utc // 14400) * 14400).groupby("b")
    r = pd.DataFrame({"ts_utc": g.ts_utc.first().index.astype(np.int64), "open": g.open.first().values, "high": g.high.max().values,
                      "low": g.low.min().values, "close": g.close.last().values, "volume": g.volume.sum().values})
    r.to_csv(f, index=False)
    return f


def yellow_1h(d, btc):
    o, h, l, c = (d[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    t = d.ts_utc.to_numpy(np.int64)
    pc = M.P.sh(c) if hasattr(M, "P") else np.r_[np.nan, c[:-1]]
    atr = pd.Series(np.fmax(np.fmax(h - l, np.abs(h - pc)), np.abs(l - pc))).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean().to_numpy()
    dv, dt, _, _ = E.major_down_line(h, c, atr)
    cs = pd.Series(c)
    m = {w: cs.rolling(w).mean().to_numpy() for w in (10, 30, 60, 200)}
    macd = (cs.ewm(span=12, adjust=False).mean() - cs.ewm(span=26, adjust=False).mean()).to_numpy()
    sg = pd.Series(macd).ewm(span=9, adjust=False).mean().to_numpy()
    sh_dv = np.r_[np.nan, dv[:-1]]
    with np.errstate(invalid="ignore"):
        sig = np.nan_to_num(((c > dv) & (pc <= sh_dv) & (dt >= 3) & (c > m[200]) & (macd > 0) & (macd > sg)).astype(float)).astype(bool)
    _, up = daily_flags(t, btc.reindex(t).ffill().to_numpy())
    lad = [m[10], m[30], m[60]]
    tr = [(x, "장세 바꾸기") for x in sim(o, h, l, c, atr, lad, sig & up, *LADX)] + [(x, "장세 바꾸기") for x in sim(o, h, l, c, atr, lad, sig & ~up, *FOURX)]
    return [(t[x[0]], x[1], vn) for x, vn in tr], c, t


def main():
    pd.set_option("display.width", 250)
    coins = sys.argv[1:] or ["XRP", "LINK"]
    raw = {s: fetch(s + "USDT") for s in dict.fromkeys(["BTC"] + coins)}
    btc1 = raw["BTC"].set_index("ts_utc").close
    f4 = {s: to4h(raw[s], OUT / f"{s}_4h.csv") for s in raw}
    btc4 = pd.read_csv(f4["BTC"]).set_index("ts_utc").close
    rows, hold = [], {}
    for coin in dict.fromkeys(coins + ["BTC"]):
        tr1, c1, t1 = yellow_1h(raw[coin], btc1)
        rows += [dict(코인=coin, 전략="1시간봉 노란 선", 매도=v, ts=int(a), pct=p) for a, p, v in tr1]
        F = M.prep(f4[coin], None if coin == "BTC" else btc4)
        o, h, l, c, atr, t, m = F["o"], F["h"], F["l"], F["c"], F["atr"], F["t"], F["m"]
        with np.errstate(invalid="ignore"):
            sig = F["ev"] & np.nan_to_num(((c > F["ma200"]) & (F["macd"] > 0) & (F["macd"] > F["sg"])).astype(float)).astype(bool)
        up, lad = F["btc50"], [m[10], m[30], m[60]]
        for vn, parts in {"장세 바꾸기": [(sig & up, LADX), (sig & ~up, FOURX)], "사다리": [(sig, LADX)], "1/3+본전": [(sig, FOURX)]}.items():
            for s_, X in parts:
                rows += [dict(코인=coin, 전략="4시간봉 정배열", 매도=vn, ts=int(t[x[0]]), pct=x[1]) for x in sim(o, h, l, c, atr, lad, s_, *X, warm=300)]
        for pn, (a, b) in PER.items():
            ta, tb = pd.Timestamp(a).timestamp(), pd.Timestamp(b).timestamp()
            cc = c1[(t1 >= ta) & (t1 < tb)]
            hold[(coin, pn)] = (cc[-1] / cc[0] - 1) * 100, float((cc / np.maximum.accumulate(cc) - 1).min() * 100)
        print(coin, "완료", flush=True)
    D = pd.DataFrame(rows).sort_values("ts")
    out = []
    for (coin, st, vn), g in D.groupby(["코인", "전략", "매도"], sort=False):
        rec = dict(코인=coin, 전략=st, 매도=vn)
        for pn, (a, b) in PER.items():
            gg = g[(g.ts >= pd.Timestamp(a).timestamp()) & (g.ts < pd.Timestamp(b).timestamp())]
            rec[f"{pn}_거래"] = len(gg); rec[f"{pn}_승률"] = (gg.pct > 0).mean() * 100 if len(gg) else np.nan
            rec[f"{pn}_수익"] = comp(gg.pct); rec[f"{pn}_낙폭"] = mdd(gg.pct)
        out.append(rec)
    R = pd.DataFrame(out)
    for coin in dict.fromkeys(coins + ["BTC"]):
        print(f"\n▶ {coin}  — 그냥 보유: 2019~2022 {hold[(coin, '2019~2022')][0]:+.0f}% (낙폭 {hold[(coin, '2019~2022')][1]:.0f}%) · "
              f"2023~2026 {hold[(coin, '2023~2026')][0]:+.0f}% (낙폭 {hold[(coin, '2023~2026')][1]:.0f}%)")
        print(R[R.코인 == coin].drop(columns="코인").round(1).to_string(index=False))


if __name__ == "__main__":
    main()
