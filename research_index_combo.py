"""각종 주가지수로 노란 선 조합 시험 — 1시간봉(야후 최근 2년) + 일봉(2000~, 세 시기)

지수: S&P500 · 나스닥100 · 다우 · 러셀2000 · 코스피 · 코스닥 · 닛케이225 · DAX · 항셍
규칙: research_stock_combo.run 과 같음 (노란 선 2번+/3번+ × 거름망 6 × 매도 2) · 비용 한쪽 0.05% (ETF·선물 수준)
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from research_stock_combo import run  # noqa: E402

IDX = {"^GSPC": "S&P500", "^NDX": "나스닥100", "^DJI": "다우", "^RUT": "러셀2000", "^KS11": "코스피", "^KQ11": "코스닥",
       "^N225": "닛케이", "^GDAXI": "DAX", "^HSI": "항셍"}
COST = 0.0005


def frame(y):
    y.columns = [q[0] if isinstance(q, tuple) else q for q in y.columns]
    y = y.dropna(subset=["Open", "High", "Low", "Close"])
    idx = y.index.tz_convert("UTC") if y.index.tz is not None else y.index.tz_localize("UTC")
    return pd.DataFrame({"ts": idx.as_unit("s").astype("int64"), "open": y.Open.to_numpy(float), "high": y.High.to_numpy(float),
                         "low": y.Low.to_numpy(float), "close": y.Close.to_numpy(float), "volume": y.Volume.to_numpy(float)})


def main():
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 200)
    rows = []
    for sym, nm in IDX.items():
        dd = frame(yf.download(sym, start="1998-01-01", interval="1d", progress=False, auto_adjust=True))
        dclose = pd.Series(dd.close.to_numpy(), index=pd.to_datetime(dd.ts, unit="s").dt.normalize())
        for x in run(dd, dclose, 5, 250, COST, 260):
            if x[3] >= pd.Timestamp("2000-01-01").timestamp():
                y = pd.to_datetime(x[3], unit="s").year
                rows.append(("일봉", nm, "~2009" if y < 2010 else ("2010~19" if y < 2020 else "2020~")) + x)
        hh = frame(yf.download(sym, period="730d", interval="1h", progress=False, auto_adjust=True))
        mid = hh.ts.median()
        for x in run(hh, dclose, 12, 480, COST, 500):
            rows.append(("1시간봉", nm, "앞" if x[3] < mid else "뒤") + x)
        print(nm, f"일봉 {len(dd)} · 1시간봉 {len(hh)}", flush=True)
    D = pd.DataFrame(rows, columns=["봉", "지수", "시기", "닿음", "거름망", "매도", "ts", "R", "pct"])
    D.to_csv(ROOT / "research_out" / "index_combo.csv", index=False)
    key = ["닿음", "거름망", "매도"]
    for tf, g in D.groupby("봉", sort=False):
        A = g.groupby(key).agg(거래=("R", "size"), 승률=("R", lambda x: (x > 0).mean() * 100), 평균R=("R", "mean"), 평균수익률=("pct", "mean"))
        per_t = g.pivot_table(index=key, columns="시기", values="R", aggfunc="mean")
        A = pd.concat([A, per_t], axis=1)
        A["모든시기+"] = (per_t > 0).all(axis=1)
        per = g.groupby(key + ["지수"]).R.mean().unstack()
        A["플러스지수"] = (per > 0).sum(axis=1).astype(str) + "/" + per.notna().sum(axis=1).astype(str)
        print(f"\n################ {tf} — 9개 지수 합쳐서 (1회 평균 R 순)")
        print(A.sort_values("평균R", ascending=False).round(2).to_string())
        best = [("3번+", "없음", "사다리10-30-60·4ATR"), ("3번+", "정배열", "사다리10-30-60·4ATR"), ("3번+", "큰 흐름+정배열", "사다리10-30-60·4ATR")]
        print("  지수별 1회 평균 R (주요 3조합):")
        print(per.reindex(best).round(2).to_string())


if __name__ == "__main__":
    main()
