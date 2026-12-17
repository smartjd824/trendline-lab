"""비트코인 · 솔라나 — '5>60>40 (준비) → 40선이 60선 위로 (5>40>60 정배열)' 신호 연구 · 1시간봉 · 업비트 + 바이낸스

1단계 신호 분석: 신호 뒤 6 · 24 · 72 · 168봉 수익(다음 봉 시가에 샀다고 보고)과 그때 지표별 차이
   지표: RSI14 구간 · MACD 0선 위 · MACD 시그널 위 · 200선 위 · 200선 상승 · BTC 일봉 50선 위 · 자기 일봉 50선 위
         · 변동성(ATR%) 높음/낮음 · 거래량 1.5배 · 60선과 거리(ATR 배수) · 준비(5>60) 기간 · 노란 하락선 위(최근 24봉 안 돌파)
2단계: 앞 2년(2023~24)에서 72봉 수익을 가장 올리는 조건을 고르고 뒤 2년(2025~26)에서도 통하는지 확인
3단계: 조건 조합 × 파는 방식 → 승률 · 수익 · 낙폭 · 최근 1년 (비용 한쪽 0.1%)
"""
from __future__ import annotations

import itertools
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import futures_engine.engine as E  # noqa: E402
from research_rsi_5m import rsi  # noqa: E402
from research_coin_combo_1h import comp, mdd  # noqa: E402
from research_coin_improve import daily_flags  # noqa: E402
import research_coin_partial as P  # noqa: E402

sh = P.sh
FILES = {("업비트", "BTC"): ROOT / "research_out/upbit1h/KRW-BTC.csv", ("업비트", "SOL"): ROOT / "research_out/upbit1h/KRW-SOL.csv",
         ("바이낸스", "BTC"): ROOT / "research_out/coin1h/BTCUSDT.csv", ("바이낸스", "SOL"): ROOT / "research_out/coin1h/SOLUSDT.csv"}
SPLIT = pd.Timestamp("2025-01-01").timestamp()


def prep(f, btc_close=None):
    d = pd.read_csv(f).reset_index(drop=True)
    o, h, l, c, v = (d[k].to_numpy(float) for k in ("open", "high", "low", "close", "volume"))
    t = d.ts_utc.to_numpy(np.int64)
    pc = sh(c)
    atr = pd.Series(np.fmax(np.fmax(h - l, np.abs(h - pc)), np.abs(l - pc))).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean().to_numpy()
    cs = pd.Series(c)
    m = {w: cs.rolling(w).mean().to_numpy() for w in (5, 10, 20, 30, 40, 60, 200)}
    with np.errstate(invalid="ignore"):
        prep_ = (m[5] > m[60]) & (m[60] > m[40])
        now_ = (m[5] > m[40]) & (m[40] > m[60])
        ev = np.nan_to_num((now_ & sh(prep_.astype(float)).astype(bool)).astype(float)).astype(bool)
    # 준비 기간: 직전까지 5>60>40이 이어진 봉 수
    run, cnt = np.zeros(len(c)), 0
    for i in range(len(c)):
        cnt = cnt + 1 if prep_[i] else 0
        run[i] = cnt
    r14 = rsi(c, 14)
    macd = (cs.ewm(span=12, adjust=False).mean() - cs.ewm(span=26, adjust=False).mean()).to_numpy()
    sg = pd.Series(macd).ewm(span=9, adjust=False).mean().to_numpy()
    dv, dt, _, _ = E.major_down_line(h, c, atr)
    with np.errstate(invalid="ignore", divide="ignore"):
        brk = np.nan_to_num(((c > dv) & (pc <= sh(dv))).astype(float))
        tl_recent = pd.Series(brk).rolling(24, min_periods=1).max().to_numpy() > 0
        volr = v / pd.Series(v).rolling(20, min_periods=10).mean().shift(1).to_numpy()
    _, own50 = daily_flags(t, c)
    b = c if btc_close is None else btc_close.reindex(t).ffill().to_numpy()
    _, btc50 = daily_flags(t, b)
    atrp = atr / c
    atrq = pd.Series(atrp).rolling(24 * 90, min_periods=500).rank(pct=True).to_numpy()   # 최근 90일 중 변동성 위치
    F = dict(t=t, o=o, h=h, l=l, c=c, atr=atr, m=m, ev=ev, run=sh(run), r14=r14, macd=macd, sg=sg,
             ma200=m[200], m200up=m[200] > sh(m[200], 24), own50=own50, btc50=btc50, atrq=atrq, volr=volr,
             ext=(c - m[60]) / atr, tl=tl_recent)
    return F


def features(F, i):
    return dict(RSI14=F["r14"][i], MACD0=F["macd"][i] > 0, MACD시그널위=F["macd"][i] > F["sg"][i], 위200=F["c"][i] > F["ma200"][i],
                상승200=bool(F["m200up"][i]), BTC50위=bool(F["btc50"][i]), 자기50위=bool(F["own50"][i]), 변동성=F["atrq"][i],
                거래량=F["volr"][i], 거리60=F["ext"][i], 준비기간=F["run"][i], 노란선돌파24=bool(F["tl"][i]))


def main():
    pd.set_option("display.width", 260); pd.set_option("display.max_rows", 200)
    now = time.time(); cut = now - 365 * 86400
    btc = {"업비트": pd.read_csv(FILES[("업비트", "BTC")]).set_index("ts_utc").close, "바이낸스": pd.read_csv(FILES[("바이낸스", "BTC")]).set_index("ts_utc").close}
    rows, data = [], {}
    for (ex, coin), f in FILES.items():
        F = prep(f, None if coin == "BTC" else btc[ex])
        data[(ex, coin)] = F
        c, o, t = F["c"], F["o"], F["t"]
        base = {k: np.nanmean(np.r_[c[k:], [np.nan] * k][1500:] / c[1500:] - 1) * 100 for k in (6, 24, 72, 168)}
        for i in np.flatnonzero(F["ev"]):
            if i < 1500 or i + 169 >= len(c):
                continue
            rec = dict(거래소=ex, 코인=coin, ts=t[i], 뒤=t[i] >= SPLIT, **features(F, i))
            for k in (6, 24, 72, 168):
                rec[f"수익{k}"] = (c[i + k] / o[i + 1] - 1) * 100
            rows.append(rec)
        print(f"{ex} {coin}: 신호 {int(F['ev'][1500:].sum())}번 · 아무 때나 샀을 때 평균 72봉 {base[72]:+.2f}% / 168봉 {base[168]:+.2f}%", flush=True)
    S = pd.DataFrame(rows)
    S.to_csv(ROOT / "research_out" / "ma_cross_events.csv", index=False)
    print("\n▶ 1단계: 신호 뒤 평균 수익 · 오른 비율")
    g = S.groupby(["거래소", "코인"])
    print(pd.concat([g.size().rename("신호"), g[["수익6", "수익24", "수익72", "수익168"]].mean().round(2),
                     g.수익72.apply(lambda x: (x > 0).mean() * 100).rename("72봉 오른 비율").round(0)], axis=1).to_string())
    # 지표별 (불리언 + 구간)
    S["RSI구간"] = pd.cut(S.RSI14, [0, 50, 60, 70, 100], labels=["<50", "50~60", "60~70", "70+"])
    S["변동성구간"] = pd.cut(S.변동성, [0, 0.33, 0.66, 1.01], labels=["낮음", "중간", "높음"])
    S["거래량1.5배"] = S.거래량 >= 1.5
    S["60선거리"] = pd.cut(S.거리60, [-99, 1, 2, 99], labels=["<1ATR", "1~2ATR", "2ATR+"])
    S["준비기간"] = pd.cut(S.준비기간, [-1, 12, 48, 1e9], labels=["~12봉", "13~48봉", "49봉+"])
    cols = ["RSI구간", "MACD0", "MACD시그널위", "위200", "상승200", "BTC50위", "자기50위", "변동성구간", "거래량1.5배", "60선거리", "준비기간", "노란선돌파24"]
    out = []
    for col in cols:
        for val, gg in S.groupby(col):
            r = dict(지표=col, 값=str(val), 신호=len(gg))
            for half, h_ in (("앞", gg[~gg.뒤]), ("뒤", gg[gg.뒤])):
                r[f"{half}_72봉평균"] = h_.수익72.mean(); r[f"{half}_오른비율"] = (h_.수익72 > 0).mean() * 100
            for (ex, cn), h_ in gg.groupby(["거래소", "코인"]):
                r[f"{ex[:1]}{cn}"] = h_.수익72.mean()
            out.append(r)
    T = pd.DataFrame(out)
    print("\n▶ 2단계: 지표별 신호 뒤 72봉(3일) 평균 수익 % · 앞(2023~24) / 뒤(2025~26) · 거래소·코인별")
    print(T.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
