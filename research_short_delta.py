"""짧은 봉(5분 · 15분)에서 여러 전략 × 델타 — 코인 5개 (바이낸스 1분봉 2023-01~2026-11, 시장가 매수량 포함)

전략 (신호 봉 종가 → 다음 봉 시가, 모두 '그 봉 기준 200선 위 & 200선 상승' 흐름 안에서만)
  돌파     : 종가 > 직전 20봉 최고가
  RSI눌림  : RSI5 < 20
  노란선   : 노란 하락선(고점 3번+, 좌우 6봉 · 최근 288봉) 종가 돌파
  정배열   : 5>60>40 → 5>40>60 & MACD 0선·시그널 위
  20선눌림 : 20>60 상승 정렬에서 저가가 20선 닿고 20선 위 양봉 마감
  델타급증 : 봉 델타/거래량 > 0.3 & 거래량 ≥ 직전 20봉 평균 2배 & 양봉            (델타 전용)
  흡수     : 봉 델타/거래량 < −0.3 인데 양봉 & 종가가 봉 위쪽 절반                (델타 전용)
델타 조건: 없음 · 봉델타+ · 강한봉델타(>0.1) · 1시간델타+ · CVD상승(4시간) · 다이버전스없음
매도: 짧게 = 목표 +1.5ATR / 손절 1ATR / 최대 24봉 · 길게 = 목표 +3ATR / 손절 1.5ATR / 최대 48봉 · 눌림형 = 5선 위 마감 / 손절 2ATR / 최대 12봉
성과: 비용 전 % → 비용 한쪽 0.04%(바이낸스 선물) · 0.1%(업비트) 빼서 · 해마다(2023~2026) · 코인별
실행: 코인마다 `python3 research_short_delta.py BTCUSDT` → 인자 없이 실행하면 합쳐서 정리
"""
from __future__ import annotations

import glob
import itertools
import sys
import warnings
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import futures_engine.engine as E  # noqa: E402
from research_rsi_5m import rsi  # noqa: E402

BIN = ROOT / "research_out" / "binance1m"
OUT = ROOT / "research_out" / "short_delta"
COINS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "BNBUSDT"]
TFS = {"5분봉": 5, "15분봉": 15}


def sh(a, k=1):
    return np.r_[np.full(k, np.nan), a[:-k]]


def load(sym):
    parts = []
    for f in sorted(glob.glob(str(BIN / f"{sym}-1m-*.zip"))):
        with zipfile.ZipFile(f) as z:
            with z.open(z.namelist()[0]) as fh:
                parts.append(pd.read_csv(fh, header=None, usecols=[0, 1, 2, 3, 4, 5, 9]))
    d = pd.concat(parts, ignore_index=True)
    d.columns = ["t", "open", "high", "low", "close", "volume", "taker_buy"]
    t = d.t.astype(np.int64)
    d["ts"] = np.where(t > 10**14, t // 10**6, t // 1000)
    return d.drop(columns="t").drop_duplicates("ts").sort_values("ts").reset_index(drop=True)


def resample(d, minutes):
    g = d.assign(b=(d.ts // (minutes * 60)) * minutes * 60).groupby("b")
    return pd.DataFrame({"ts": g.ts.first().index.astype(np.int64), "open": g.open.first().values, "high": g.high.max().values,
                         "low": g.low.min().values, "close": g.close.last().values, "volume": g.volume.sum().values, "taker_buy": g.taker_buy.sum().values})


def sim(o, h, l, c, atr, ma5, sig, mode, warm=1000):
    """→ (진입봉, 비용 전 %)."""
    if mode == "짧게":
        tp_m, sl_m, cap = 1.5, 1.0, 24
    elif mode == "길게":
        tp_m, sl_m, cap = 3.0, 1.5, 48
    else:
        tp_m, sl_m, cap = None, 2.0, 12
    out, i, n = [], warm, len(c)
    idx = np.flatnonzero(sig)
    k = np.searchsorted(idx, warm)
    while k < len(idx):
        i = idx[k]
        if i >= n - 1:
            break
        if not np.isfinite(atr[i]) or atr[i] <= 0:
            k += 1; continue
        ei, ep, a = i + 1, o[i + 1], atr[i]
        stop, tp = ep - sl_m * a, (ep + tp_m * a if tp_m else None)
        xp, j = None, ei
        while j < n:
            if l[j] <= stop:
                xp = min(o[j], stop) if j > ei else stop; break
            if tp is not None and h[j] >= tp:
                xp = max(o[j], tp) if j > ei else tp; break
            if j + 1 < n and ((mode == "눌림형" and c[j] > ma5[j]) or j - ei + 1 >= cap):
                xp = o[j + 1]; j += 1; break
            j += 1
        if xp is None:
            xp, j = c[-1], n - 1
        out.append((ei, (xp / ep - 1) * 100))
        k = np.searchsorted(idx, j + 1)
    return out


def one(sym):
    d1 = load(sym)
    for tfn, mins in TFS.items():
        d = resample(d1, mins)
        o, h, l, c, v, tb = (d[k].to_numpy(float) for k in ("open", "high", "low", "close", "volume", "taker_buy"))
        t = d.ts.to_numpy(np.int64)
        pc = sh(c)
        atr = pd.Series(np.fmax(np.fmax(h - l, np.abs(h - pc)), np.abs(l - pc))).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean().to_numpy()
        cs = pd.Series(c)
        m = {w: cs.rolling(w).mean().to_numpy() for w in (5, 20, 40, 60, 200)}
        r5 = rsi(c, 5)
        macd = (cs.ewm(span=12, adjust=False).mean() - cs.ewm(span=26, adjust=False).mean()).to_numpy()
        sg = pd.Series(macd).ewm(span=9, adjust=False).mean().to_numpy()
        delta = 2 * tb - v
        dr = np.where(v > 0, delta / np.maximum(v, 1e-12), 0.0)
        W = 60 // mins                                      # 1시간
        cvd = np.cumsum(delta)
        dsum = pd.Series(delta).rolling(W, min_periods=1).sum().to_numpy()
        cvd_up = cvd > sh(cvd, 4 * W)
        hi = pd.Series(c).rolling(4 * W, min_periods=W).max().to_numpy()
        chi = pd.Series(cvd).rolling(4 * W, min_periods=W).max().to_numpy()
        crng = chi - pd.Series(cvd).rolling(4 * W, min_periods=W).min().to_numpy()
        hh = pd.Series(h).rolling(20).max().shift(1).to_numpy()
        volr = v / pd.Series(v).rolling(20, min_periods=10).mean().shift(1).to_numpy()
        dv, dt, _, _ = E.major_down_line(h, c, atr, 6, 288)
        nz = lambda x: np.nan_to_num(np.asarray(x, float)).astype(bool)  # noqa: E731
        with np.errstate(invalid="ignore", divide="ignore"):
            trend = nz((c > m[200]) & (m[200] > sh(m[200], 12)))
            ready = (m[5] > m[60]) & (m[60] > m[40])
            S = {"돌파": nz(c > hh), "RSI눌림": nz(r5 < 20), "노란선": nz((c > dv) & (pc <= sh(dv)) & (dt >= 3)),
                 "정배열": nz((m[5] > m[40]) & (m[40] > m[60]) & sh(ready.astype(float)).astype(bool) & (macd > 0) & (macd > sg)),
                 "20선눌림": nz((m[20] > m[60]) & (l <= m[20]) & (c > m[20]) & (c > o)),
                 "델타급증": nz((dr > 0.3) & (volr >= 2) & (c > o)),
                 "흡수": nz((dr < -0.3) & (c > o) & (c >= (h + l) / 2))}
            DF = {"없음": np.ones(len(c), bool), "봉델타+": dr > 0, "강한봉델타": dr > 0.1, "1시간델타+": dsum > 0, "CVD상승": nz(cvd_up),
                  "다이버전스없음": ~nz((c >= 0.995 * hi) & (cvd < chi - 0.3 * crng))}
        yr = pd.to_datetime(t, unit="s").year.to_numpy()
        rows = []
        for (sn, ss), (fn, fs) in itertools.product(S.items(), DF.items()):
            if sn in ("델타급증", "흡수") and fn != "없음":
                continue
            sig = ss & trend & fs
            for xn in ("짧게", "길게", "눌림형"):
                if xn == "눌림형" and sn not in ("RSI눌림", "20선눌림", "흡수"):
                    continue
                for ei, g in sim(o, h, l, c, atr, m[5], sig, xn):
                    rows.append((sym[:3], tfn, sn, fn, xn, int(yr[ei]), g))
        OUT.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows, columns=["코인", "봉", "전략", "델타", "매도", "해", "gross"]).to_csv(OUT / f"{sym[:3]}_{mins}.csv.gz", index=False)
        print(sym, tfn, "끝", len(rows), flush=True)


def summary():
    pd.set_option("display.width", 280); pd.set_option("display.max_rows", 400)
    D = pd.concat([pd.read_csv(f) for f in sorted(OUT.glob("*.csv.gz"))])
    key = ["봉", "전략", "델타", "매도"]
    out = []
    for k, g in D.groupby(key, sort=False):
        rec = dict(zip(key, k), 거래=len(g), 비용전_평균=g.gross.mean(), 비용전_승률=(g.gross > 0).mean() * 100)
        for cn, cost in (("0.04%", 0.04), ("0.1%", 0.1)):
            net = g.gross - 2 * cost
            rec[f"{cn}_평균"] = net.mean(); rec[f"{cn}_승률"] = (net > 0).mean() * 100
            yrs = g.assign(n=net).groupby("해").n.mean()
            rec[f"{cn}_해마다+"] = bool((yrs > 0).all() and len(yrs) == 4)
            rec[f"{cn}_플러스코인"] = int((g.assign(n=net).groupby("코인").n.mean() > 0).sum())
        yrs0 = g.groupby("해").gross.mean()
        rec["비용전_해마다+"] = bool((yrs0 > 0).all() and len(yrs0) == 4)
        rec["비용전_플러스코인"] = int((g.groupby("코인").gross.mean() > 0).sum())
        out.append(rec)
    R = pd.DataFrame(out)
    R.to_csv(OUT / "summary.csv", index=False)
    print(f"조합 {len(R)}개")
    for cn in ("0.04%", "0.1%"):
        ok = R[R[f"{cn}_해마다+"] & (R[f"{cn}_플러스코인"] >= 4) & (R.거래 >= 200)]
        print(f"\n▶ 비용 한쪽 {cn}: 해마다 플러스 & 4코인+ 플러스 & 거래 200+ → {len(ok)}개")
        if len(ok):
            print(ok.sort_values(f"{cn}_평균", ascending=False).head(15).round(3).to_string(index=False))
    ok0 = R[R["비용전_해마다+"] & (R.비용전_플러스코인 >= 4) & (R.거래 >= 200)]
    print(f"\n▶ 비용 0이라면: 해마다 플러스 & 4코인+ → {len(ok0)}개 / {len(R)} · 상위 15 (비용 전 1회 평균 %)")
    print(ok0.sort_values("비용전_평균", ascending=False).head(15)[key + ["거래", "비용전_평균", "비용전_승률", "0.04%_평균", "0.1%_평균"]].round(3).to_string(index=False))
    print("\n▶ 델타 효과: 같은 전략·매도에서 델타 조건별 비용 전 1회 평균 % (없음 대비)")
    base = R[R.델타 == "없음"].set_index(["봉", "전략", "매도"]).비용전_평균
    R2 = R[~R.전략.isin(["델타급증", "흡수"])].copy()
    R2["없음대비"] = R2.apply(lambda r: r.비용전_평균 - base.get((r.봉, r.전략, r.매도), np.nan), axis=1)
    print(R2.pivot_table(index=["봉", "전략"], columns="델타", values="없음대비", aggfunc="mean").round(3).to_string())
    print("\n▶ 델타 전용 전략")
    print(R[R.전략.isin(["델타급증", "흡수"])][key + ["거래", "비용전_평균", "비용전_승률", "0.04%_평균", "0.1%_평균", "비용전_해마다+", "비용전_플러스코인"]].round(3).to_string(index=False))


if __name__ == "__main__":
    one(sys.argv[1]) if len(sys.argv) > 1 else summary()
