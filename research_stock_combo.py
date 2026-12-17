"""대표 주식으로 노란 선 조합 시험 — 미국 7 · 한국 7, 1시간봉(야후 최근 2년) + 일봉(사이트 자료 2019~)

매수 바탕: 노란 하락선 2번+ / 3번+ 위로 종가 돌파 → 다음 봉 시가  (1시간봉 좌우 12·최근 480봉 / 일봉 좌우 5·최근 250봉)
거름망: 없음 · 정배열(5>25>75) · 정배열+5·25·75 상승 · 일봉 큰 흐름(50>200) · 큰 흐름+정배열 · 정배열+거래량 1.5배
매도: 사다리 10→30→60 · 손절 4ATR (📐·🪙 지금 방식) / 사다리 25→75 · 손절 2ATR
비용: 사이트 매매 비용 (미국 한쪽 0.1% · 한국 0.25%) · 앞 절반/뒤 절반 · 종목별 평균
"""
from __future__ import annotations

import itertools
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import futures_engine.engine as E  # noqa: E402
from research_tl_coin_stock import sh, sim_long  # noqa: E402
from backend.rotation import COST  # noqa: E402

US = ["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA"]
KR = ["005930.KS", "000660.KS", "005380.KS", "035420.KS", "035720.KS", "373220.KS", "068270.KS"]
NAME = {"005930.KS": "삼성전자", "000660.KS": "SK하이닉스", "005380.KS": "현대차", "035420.KS": "NAVER", "035720.KS": "카카오",
        "373220.KS": "LG엔솔", "068270.KS": "셀트리온"}


def run(df, daily_close, k, L, cost, warm):
    o, h, l, c, v = (df[x].to_numpy(float) for x in ("open", "high", "low", "close", "volume"))
    t = df.ts.to_numpy(np.int64)
    pc = sh(c)
    atr = pd.Series(np.fmax(np.fmax(h - l, np.abs(h - pc)), np.abs(l - pc))).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean().to_numpy()
    dv, dt, _, _ = E.major_down_line(h, c, atr, k, L)
    cs = pd.Series(c)
    m = {w: cs.rolling(w).mean().to_numpy() for w in (5, 10, 25, 30, 60, 75)}
    up = lambda x: np.nan_to_num((x > sh(x, 5)).astype(float)).astype(bool)  # noqa: E731
    with np.errstate(invalid="ignore", divide="ignore"):
        brk = np.nan_to_num(((c > dv) & (pc <= sh(dv))).astype(float)).astype(bool)
        al = np.nan_to_num(((m[5] > m[25]) & (m[25] > m[75])).astype(float)).astype(bool)
        vol = np.nan_to_num(v / pd.Series(v).rolling(20, min_periods=10).mean().shift(1).to_numpy()) >= 1.5
    rise = al & up(m[5]) & up(m[25]) & up(m[75])
    # 일봉 큰 흐름: 전날까지 완성된 일봉 50>200
    dc = daily_close
    regd = (dc.rolling(50).mean() > dc.rolling(200).mean()).shift(1)
    day = pd.to_datetime(t, unit="s").normalize()
    reg = regd.reindex(day, method="ffill").fillna(False).to_numpy(bool)
    F = {"없음": np.ones(len(c), bool), "정배열": al, "정배열+상승": rise, "큰 흐름": reg, "큰 흐름+정배열": reg & al, "정배열+거래량": al & vol}
    X = {"사다리10-30-60·4ATR": ([m[10], m[30], m[60]], 4.0), "사다리25→75·2ATR": ([m[25], m[75]], 2.0)}
    out = []
    for (tn, tm), (fn, fm), (xn, (lad, sm)) in itertools.product((("3번+", dt >= 3), ("2번+", dt >= 2)), F.items(), X.items()):
        for ts_, r, ret in sim_long(o, l, c, atr, t, brk & tm & fm, sm, cost, ladder=lad, warm=warm):
            out.append((tn, fn, xn, ts_, r, ret))
    return out


def main():
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 100)
    from strategy_lab import build_indicator_map
    ind = build_indicator_map()
    rows = []
    for sym in US + KR:
        mkt = "US" if sym in US else "KR"
        cost = COST["US"] if mkt == "US" else COST["KOSPI"]
        dd = ind[sym].dropna(subset=["open", "high", "low", "close"])
        dclose = pd.Series(dd.close.to_numpy(float), index=pd.to_datetime(dd.date).dt.normalize())
        # 일봉
        dfd = pd.DataFrame({"ts": pd.to_datetime(dd.date).to_numpy().astype("datetime64[s]").astype(np.int64), "open": dd.open.to_numpy(float),
                            "high": dd.high.to_numpy(float), "low": dd.low.to_numpy(float), "close": dd.close.to_numpy(float), "volume": dd.volume.to_numpy(float)})
        for x in run(dfd, dclose, 5, 250, cost, 260):
            if x[3] >= pd.Timestamp("2020-01-01").timestamp():
                rows.append(("일봉", mkt, sym) + x)
        # 1시간봉
        y = yf.download(sym, period="730d", interval="1h", progress=False, auto_adjust=True)
        y.columns = [q[0] if isinstance(q, tuple) else q for q in y.columns]
        y = y.dropna()
        dfh = pd.DataFrame({"ts": y.index.tz_convert("UTC").as_unit("s").astype("int64"), "open": y.Open.to_numpy(), "high": y.High.to_numpy(),
                            "low": y.Low.to_numpy(), "close": y.Close.to_numpy(), "volume": y.Volume.to_numpy(float)})
        for x in run(dfh, dclose, 12, 480, cost, 500):
            rows.append(("1시간봉", mkt, sym) + x)
        print(sym, len(dfh), "시간봉", flush=True)
    D = pd.DataFrame(rows, columns=["봉", "시장", "종목", "닿음", "거름망", "매도", "ts", "R", "pct"])
    D.to_csv(ROOT / "research_out" / "stock_combo.csv", index=False)
    key = ["닿음", "거름망", "매도"]
    for (tf, mk), g in D.groupby(["봉", "시장"], sort=False):
        mid = g.ts.median()
        A = g.groupby(key, sort=False).agg(거래=("R", "size"), 승률=("R", lambda x: (x > 0).mean() * 100), 평균R=("R", "mean"), 평균수익률=("pct", "mean"))
        A["앞"] = g[g.ts < mid].groupby(key).R.mean()
        A["뒤"] = g[g.ts >= mid].groupby(key).R.mean()
        per = g.groupby(key + ["종목"]).R.mean().unstack()
        A["플러스종목"] = (per > 0).sum(axis=1).astype(str) + "/" + per.notna().sum(axis=1).astype(str)
        A["합%(종목평균)"] = g.groupby(key + ["종목"]).pct.sum().unstack().mean(axis=1)
        print(f"\n▶ {tf} · {'미국 7' if mk == 'US' else '한국 7'} — 1회 평균 R 순")
        print(A.sort_values("평균R", ascending=False).round(2).to_string())


if __name__ == "__main__":
    main()
