"""델타(시장가 매수 − 시장가 매도) · 누적 델타(CVD)를 코인 전략에 — 바이낸스 1시간봉(시장가 매수량 포함) 2018-06~
1) 신호 분석: 📊 4시간봉 정배열 신호 · 🪙 1시간봉 노란 선 신호 뒤 수익이 델타에 따라 다른지 (BTC XRP LINK ETH SOL)
2) 매수 거름망: 지금 전략(📊 BTC·XRP 4시간봉 / 🪙 LINK 1시간봉)에 델타 조건
3) 매도: 보유 중 큰 −델타가 이어지면 먼저 팔기
기간: 2019~2022 / 2023~2026 · 비용 한쪽 0.1% · 매도 기본 = 장세 바꾸기(BTC 일봉 50선)
델타 조건 (신호 봉 기준, W = 1시간봉 24봉 · 4시간봉 6봉 = 하루)
  봉델타+ : 신호 봉 델타 > 0      강한봉델타 : 신호 봉 델타/거래량 > 0.1
  하루델타+ : 최근 W봉 델타 합 > 0    CVD상승 : CVD가 4W봉 전보다 위
  다이버전스없음 : 가격이 4W봉 최고 근처인데 CVD는 4W봉 최고보다 한참 아래인 경우 제외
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
from research_coin_combo_1h import comp, mdd  # noqa: E402
from research_coin_improve import daily_flags  # noqa: E402

API = "https://data-api.binance.vision/api/v3/klines"
OUT = ROOT / "research_out" / "delta1h"
COINS = ["BTC", "XRP", "LINK", "ETH", "SOL"]
PER = {"2019~2022": (pd.Timestamp("2019-01-01").timestamp(), pd.Timestamp("2023-01-01").timestamp()),
       "2023~2026": (pd.Timestamp("2023-01-01").timestamp(), pd.Timestamp("2027-01-01").timestamp())}
COST = 0.001
LADX, FOURX = (4.0, None, 0, False), (3.0, 2.0, 1 / 3, True)


def sh(a, k=1):
    return np.r_[np.full(k, np.nan), a[:-k]]


def fetch(sym):
    f = OUT / f"{sym}.csv"
    if f.exists() and time.time() - f.stat().st_mtime < 86400:
        return pd.read_csv(f)
    rows, start, end = [], int(pd.Timestamp("2018-06-01", tz="UTC").timestamp() * 1000), int(time.time() * 1000)
    with httpx.Client(timeout=30) as cl:
        while start < end:
            k = cl.get(API, params=dict(symbol=sym, interval="1h", limit=1000, startTime=start)).json()
            if not k:
                break
            rows += [x for x in k if x[6] < end]
            start = k[-1][0] + 1
            if len(k) < 1000:
                break
    d = pd.DataFrame(rows)
    d = pd.DataFrame({"ts_utc": (d[0].astype(np.int64) // 1000), "open": d[1].astype(float), "high": d[2].astype(float), "low": d[3].astype(float),
                      "close": d[4].astype(float), "volume": d[5].astype(float), "taker_buy": d[9].astype(float)}).drop_duplicates("ts_utc")
    OUT.mkdir(parents=True, exist_ok=True)
    d.to_csv(f, index=False)
    return d


def to4h(d):
    g = d.assign(b=(d.ts_utc // 14400) * 14400).groupby("b")
    return pd.DataFrame({"ts_utc": g.ts_utc.first().index.astype(np.int64), "open": g.open.first().values, "high": g.high.max().values,
                         "low": g.low.min().values, "close": g.close.last().values, "volume": g.volume.sum().values, "taker_buy": g.taker_buy.sum().values})


def sim(o, h, l, c, atr, lad, sig, stop_m, tp_m, frac, be, ex=None, warm=300):
    out, i, n = [], warm, len(c)
    while i < n - 1:
        if not sig[i] or not np.isfinite(atr[i]) or atr[i] <= 0:
            i += 1; continue
        ei, ep, a = i + 1, o[i + 1], atr[i]
        stop, tp = ep - stop_m * a, (ep + tp_m * a if tp_m else None)
        parts, left, stage, j = [], 1.0, 0, ei
        while j < n and left > 0:
            if l[j] <= stop:
                parts.append((left, min(o[j], stop) if j > ei else stop)); left = 0; break
            if tp is not None and h[j] >= tp:
                parts.append((frac, max(o[j], tp) if j > ei else tp)); left -= frac; tp = None
                if be:
                    stop = max(stop, ep)
            if j + 1 < n:
                st = 0
                while st + 1 < 3 and lad[st][j] >= lad[st + 1][j]:
                    st += 1
                stage = max(stage, st)
                if (np.isfinite(lad[stage][j]) and c[j] < lad[stage][j]) or j - ei + 1 >= 240 or (ex is not None and ex[j]):
                    parts.append((left, o[j + 1])); left = 0; j += 1; break
            j += 1
        if left > 0:
            parts.append((left, c[-1])); j = n - 1
        out.append((ei, (sum(w * (px / ep - 1) for w, px in parts) - 2 * COST) * 100))
        i = j + 1
    return out


def feats(d, W, btc_close):
    o, h, l, c, v, tb = (d[k].to_numpy(float) for k in ("open", "high", "low", "close", "volume", "taker_buy"))
    t = d.ts_utc.to_numpy(np.int64)
    pc = sh(c)
    atr = pd.Series(np.fmax(np.fmax(h - l, np.abs(h - pc)), np.abs(l - pc))).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean().to_numpy()
    cs = pd.Series(c)
    m = {w: cs.rolling(w).mean().to_numpy() for w in (5, 10, 30, 40, 60, 200)}
    macd = (cs.ewm(span=12, adjust=False).mean() - cs.ewm(span=26, adjust=False).mean()).to_numpy()
    sg = pd.Series(macd).ewm(span=9, adjust=False).mean().to_numpy()
    delta = 2 * tb - v
    dr = np.where(v > 0, delta / np.maximum(v, 1e-12), 0)
    cvd = np.cumsum(delta)
    dsum = pd.Series(delta).rolling(W, min_periods=1).sum().to_numpy()
    cvd_up = cvd > sh(cvd, 4 * W)
    hi = pd.Series(c).rolling(4 * W, min_periods=W).max().to_numpy()
    chi = pd.Series(cvd).rolling(4 * W, min_periods=W).max().to_numpy()
    crng = pd.Series(cvd).rolling(4 * W, min_periods=W).max().to_numpy() - pd.Series(cvd).rolling(4 * W, min_periods=W).min().to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        div = (c >= 0.98 * hi) & (cvd < chi - 0.3 * crng)
        neg_streak = pd.Series((dr < -0.1).astype(float)).rolling(3).sum().to_numpy() >= 3
        neg_day = dsum < -np.nanmedian(np.abs(dsum)) * 3
    filt = np.nan_to_num(((c > m[200]) & (macd > 0) & (macd > sg)).astype(float)).astype(bool)
    _, up = daily_flags(t, btc_close.reindex(t).ffill().to_numpy())
    D = {"없음": np.ones(len(c), bool), "봉델타+": dr > 0, "강한봉델타(>0.1)": dr > 0.1, "하루델타+": dsum > 0, "CVD상승": np.nan_to_num(cvd_up.astype(float)).astype(bool),
         "다이버전스없음": ~np.nan_to_num(div.astype(float)).astype(bool), "하루델타+&CVD상승": (dsum > 0) & np.nan_to_num(cvd_up.astype(float)).astype(bool)}
    EX = {"없음": None, "−델타 3봉 연속": np.nan_to_num(neg_streak.astype(float)).astype(bool), "하루 큰 −델타": np.nan_to_num(neg_day.astype(float)).astype(bool)}
    return dict(o=o, h=h, l=l, c=c, t=t, atr=atr, m=m, filt=filt, up=up, D=D, EX=EX)


def ma_signal(F):
    m = F["m"]
    with np.errstate(invalid="ignore"):
        ready = (m[5] > m[60]) & (m[60] > m[40])
        return np.nan_to_num(((m[5] > m[40]) & (m[40] > m[60]) & sh(ready.astype(float)).astype(bool)).astype(float)).astype(bool) & F["filt"]


def tl_signal(F):
    h, c = F["h"], F["c"]
    dv, dt, _, _ = E.major_down_line(h, c, F["atr"])
    with np.errstate(invalid="ignore"):
        return np.nan_to_num(((c > dv) & (sh(c) <= sh(dv)) & (dt >= 3)).astype(float)).astype(bool) & F["filt"]


def main():
    pd.set_option("display.width", 260); pd.set_option("display.max_rows", 300)
    raw = {s: fetch(s + "USDT") for s in COINS}
    btc1 = raw["BTC"].set_index("ts_utc").close
    btc4 = to4h(raw["BTC"]).set_index("ts_utc").close
    FE = {}
    for s in COINS:
        FE[(s, "4h")] = feats(to4h(raw[s]), 6, btc4)
        FE[(s, "1h")] = feats(raw[s], 24, btc1)
        print(s, "준비", flush=True)
    # 1) 신호 분석
    ev_rows = []
    for (s, tf), F in FE.items():
        sig = ma_signal(F) if tf == "4h" else tl_signal(F)
        k = 18 if tf == "4h" else 72                           # 3일 뒤
        for i in np.flatnonzero(sig):
            if i < 300 or i + k + 1 >= len(F["c"]):
                continue
            r = dict(코인=s, 전략="📊 4h 정배열" if tf == "4h" else "🪙 1h 노란 선", ts=F["t"][i], 수익3일=(F["c"][i + k] / F["o"][i + 1] - 1) * 100)
            for dn, da in F["D"].items():
                r[dn] = bool(da[i])
            ev_rows.append(r)
    S = pd.DataFrame(ev_rows)
    S["기간"] = np.where(S.ts < PER["2023~2026"][0], "2019~2022", "2023~2026")
    print("\n▶ 1) 신호 뒤 3일 수익 % — 델타 조건 맞을 때 / 안 맞을 때 (5코인 합쳐서)")
    out = []
    for st, g in S.groupby("전략"):
        for dn in list(FE[("BTC", "4h")]["D"])[1:]:
            rec = dict(전략=st, 조건=dn, 맞음_n=int(g[dn].sum()))
            for per in ("2019~2022", "2023~2026"):
                gg = g[g.기간 == per]
                rec[f"{per} 맞음"] = gg[gg[dn]].수익3일.mean(); rec[f"{per} 안맞음"] = gg[~gg[dn]].수익3일.mean()
            rec["맞음 오른비율"] = (g[g[dn]].수익3일 > 0).mean() * 100; rec["안맞음 오른비율"] = (g[~g[dn]].수익3일 > 0).mean() * 100
            rec["맞음>안맞음 코인수"] = sum(g[(g.코인 == c_) & g[dn]].수익3일.mean() > g[(g.코인 == c_) & ~g[dn]].수익3일.mean() for c_ in COINS)
            out.append(rec)
    print(pd.DataFrame(out).round(2).to_string(index=False))
    # 2) 3) 매매
    rows = []
    for (s, tf), F in [((s, "4h"), FE[(s, "4h")]) for s in ("BTC", "XRP")] + [(("LINK", "1h"), FE[("LINK", "1h")])]:
        base = ma_signal(F) if tf == "4h" else tl_signal(F)
        lad = [F["m"][10], F["m"][30], F["m"][60]]
        warm = 300 if tf == "4h" else 1500
        for dn, da in F["D"].items():
            for xn, ex in F["EX"].items():
                if dn != "없음" and xn != "없음":
                    continue
                sig = base & da
                for s_, X in ((sig & F["up"], LADX), (sig & ~F["up"], FOURX)):
                    for ei, pct in sim(F["o"], F["h"], F["l"], F["c"], F["atr"], lad, s_, *X, ex=ex, warm=warm):
                        rows.append(dict(코인=s, 매수델타=dn, 매도델타=xn, ts=int(F["t"][ei]), pct=pct))
    D = pd.DataFrame(rows)
    out = []
    for (s, dn, xn), g in D.groupby(["코인", "매수델타", "매도델타"], sort=False):
        rec = dict(코인=s, 매수_델타=dn, 매도_델타=xn)
        for per, (a, b) in PER.items():
            gg = g[(g.ts >= a) & (g.ts < b)].sort_values("ts")
            rec[f"{per}_거래"] = len(gg); rec[f"{per}_승률"] = (gg.pct > 0).mean() * 100 if len(gg) else np.nan
            rec[f"{per}_수익"] = comp(gg.pct); rec[f"{per}_낙폭"] = mdd(gg.pct)
        out.append(rec)
    R = pd.DataFrame(out)
    print("\n▶ 2)·3) 지금 전략에 델타 — 매수 거름망 / 매도 (장세 바꾸기 기준)")
    for s in ("BTC", "XRP", "LINK"):
        print(f"\n  {s}")
        print(R[R.코인 == s].drop(columns="코인").round(1).to_string(index=False))


if __name__ == "__main__":
    main()
