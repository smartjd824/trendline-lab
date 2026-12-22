"""기울기 조건(주식에서 고른 그대로)을 선물 · 코인 일봉에 — 처음 보는 자료로 확인
선물: 야후 일봉 21종목 2000~ (~2009 / 2010~19 / 2020~) · 비용 1.5틱
코인: 바이낸스 일봉 상위 10개 2018~ (2018~20 / 2021~22 / 2023~) · 비용 한쪽 0.1%
매수 A 노란 선(2번+) · B 5>20>40 전환 · A+B / 기울기: 없음 · 60선 상승 전환 · 기울기 정배열(20>60>0) · 20선 가속 / 큰 흐름 50>200 함께·없이
매도: 사다리 10-30-60 · 손절 4ATR · 최대 120봉
"""
from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import futures_engine.engine as E  # noqa: E402
from research_squeeze import sim, sh  # noqa: E402
from research_squeeze2 import roll  # noqa: E402
from research_rsi_period import TICK  # noqa: E402

COINS = ["BTC", "ETH", "XRP", "BNB", "SOL", "ADA", "LINK", "AVAX", "TRX", "LTC"]


def signals(o, h, l, c):
    pc = sh(c)
    atr = pd.Series(np.fmax(np.fmax(h - l, np.abs(h - pc)), np.abs(l - pc))).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean().to_numpy()
    cs = pd.Series(c)
    m = {w: cs.rolling(w).mean().to_numpy() for w in (5, 10, 20, 30, 40, 50, 60, 200)}
    nz = lambda x: np.nan_to_num(np.asarray(x, float)).astype(bool)  # noqa: E731
    with np.errstate(invalid="ignore", divide="ignore"):
        s20 = (m[20] / sh(m[20], 5) - 1) * 100
        s60 = (m[60] / sh(m[60], 5) - 1) * 100
        C = {"없음": np.ones(len(c), bool), "60선 상승 전환": nz(s60 > 0) & roll(nz(s60 < 0), 20),
             "기울기 정배열": nz((s20 > s60) & (s60 > 0)), "20선 가속": nz((s20 > 0) & (s20 > sh(s20, 5)))}
        reg = nz(m[50] > m[200])
        al = nz((m[5] > m[20]) & (m[20] > m[40]))
        B = al & ~sh(al.astype(float)).astype(bool)
        dv, dt, _, _ = E.major_down_line(h, c, atr, 5, 250)
        A = nz((c > dv) & (pc <= sh(dv)) & (dt >= 2))
    AB = (A & roll(B, 6)) | (B & roll(A, 6))
    return atr, [m[10], m[30], m[60]], {"A 노란 선": A, "B 5>20>40": B, "A+B": AB}, C, reg


def run(name, o, h, l, c, years, cost, per):
    atr, lad, S, C, reg = signals(o, h, l, c)
    rows = []
    for sn, s_ in S.items():
        for cn, cm in C.items():
            for rn, rm in (("단독", np.ones(len(c), bool)), ("+큰 흐름", reg)):
                for i, pct, _ in sim(o, l, c, atr, lad, s_ & cm & rm, cost):
                    rows.append((name, sn, cn, rn, pct, per(years[i])))
    return rows


def fetch_coin(sym):
    f = ROOT / "research_out" / "coin1d" / f"{sym}.csv"
    if f.exists() and time.time() - f.stat().st_mtime < 86400:
        return pd.read_csv(f)
    k = httpx.get("https://data-api.binance.vision/api/v3/klines", params=dict(symbol=sym, interval="1d", limit=1000,
                  startTime=int(pd.Timestamp("2017-08-01", tz="UTC").timestamp() * 1000)), timeout=30).json()
    rows = list(k)
    while len(k) == 1000:
        k = httpx.get("https://data-api.binance.vision/api/v3/klines", params=dict(symbol=sym, interval="1d", limit=1000, startTime=k[-1][0] + 1), timeout=30).json()
        rows += k
    d = pd.DataFrame(rows).iloc[:, :5].astype(float)
    d.columns = ["ms", "open", "high", "low", "close"]
    d = d[d.ms + 86400000 < time.time() * 1000]
    f.parent.mkdir(parents=True, exist_ok=True)
    d.to_csv(f, index=False)
    return d


def show(D, title, periods):
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 200)
    print(f"\n################ {title}")
    for sn in ("A+B", "A 노란 선", "B 5>20>40"):
        out = []
        for (cn, rn), g in D[D.신호 == sn].groupby(["기울기", "흐름"], sort=False):
            g2 = g.pct.sort_values()
            rec = dict(기울기=cn, 흐름=rn, 거래=len(g), 승률=(g.pct > 0).mean() * 100, 평균=g.pct.mean(),
                       큰거래1퍼뺀=g2.iloc[: max(1, int(len(g2) * 0.99))].mean())
            for p in periods:
                rec[p] = g[g.기간 == p].pct.mean()
            rec["플러스종목"] = f"{int((g.groupby('종목').pct.mean() > 0).sum())}/{g.종목.nunique()}"
            out.append(rec)
        print(f"\n▶ {sn}")
        print(pd.DataFrame(out).sort_values(["흐름", "평균"], ascending=[True, False]).round(2).to_string(index=False))


def main():
    rows = []
    for sym, tick in TICK.items():
        y = yf.download(sym, start="1999-01-01", interval="1d", progress=False, auto_adjust=False)
        y.columns = [q[0] if isinstance(q, tuple) else q for q in y.columns]
        y = y.dropna(subset=["Open", "High", "Low", "Close"])
        y = y[(y.Close > 0) & (y.Low > 0)]
        if len(y) < 600:
            continue
        o, h, l, c = (y[k].to_numpy(float) for k in ("Open", "High", "Low", "Close"))
        cost = 1.5 * tick / float(np.median(c))
        rows += run(sym[:-2], o, h, l, c, y.index.year.to_numpy(), cost, lambda yy: "~2009" if yy < 2010 else ("2010~19" if yy < 2020 else "2020~"))
    D = pd.DataFrame(rows, columns=["종목", "신호", "기울기", "흐름", "pct", "기간"])
    D.to_csv(ROOT / "research_out" / "slope_futures.csv", index=False)
    show(D, f"선물 일봉 {D.종목.nunique()}종목 (2000~)", ["~2009", "2010~19", "2020~"])
    rows = []
    for s in COINS:
        d = fetch_coin(s + "USDT")
        o, h, l, c = (d[k].to_numpy(float) for k in ("open", "high", "low", "close"))
        yrs = pd.to_datetime(d.ms, unit="ms").dt.year.to_numpy()
        rows += run(s, o, h, l, c, yrs, 0.001, lambda yy: "2018~20" if yy <= 2020 else ("2021~22" if yy <= 2022 else "2023~"))
    D = pd.DataFrame(rows, columns=["종목", "신호", "기울기", "흐름", "pct", "기간"])
    D.to_csv(ROOT / "research_out" / "slope_coins.csv", index=False)
    show(D, "코인 일봉 상위 10개 (2018~)", ["2018~20", "2021~22", "2023~"])


if __name__ == "__main__":
    main()
