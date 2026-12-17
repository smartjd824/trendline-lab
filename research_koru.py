"""KORU(한국 3배 ETF) 노란 선 조합 시험 — EWY(1배) · 코스피 지수와 비교. 1시간봉(최근 2년) + 일봉(상장 이후)
규칙: research_stock_combo.run · 비용 한쪽 0.1% · 큰 흐름 = 그 종목 자신의 일봉 50>200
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
from research_index_combo import frame  # noqa: E402

SYMS = {"KORU": "KORU 3배", "EWY": "EWY 1배", "^KS11": "코스피 지수"}


def main():
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 100)
    rows, bh = [], {}
    for sym, nm in SYMS.items():
        dd = frame(yf.download(sym, start="2013-01-01", interval="1d", progress=False, auto_adjust=True))
        dclose = pd.Series(dd.close.to_numpy(), index=pd.to_datetime(dd.ts, unit="s").dt.normalize())
        for x in run(dd, dclose, 5, 250, 0.001, 260):
            y = pd.to_datetime(x[3], unit="s").year
            rows.append(("일봉", nm, "~2019" if y < 2020 else ("2020~22" if y < 2023 else "2023~")) + x)
        hh = frame(yf.download(sym, period="730d", interval="1h", progress=False, auto_adjust=True))
        mid = hh.ts.median()
        for x in run(hh, dclose, 12, 480, 0.001, 500):
            rows.append(("1시간봉", nm, "앞" if x[3] < mid else "뒤") + x)
        c = dd.close.to_numpy()
        yrs = (dd.ts.iat[-1] - dd.ts.iat[0]) / 86400 / 365.25
        eq = c / c[0]
        h2 = hh.close.to_numpy()
        bh[nm] = dict(상장후_연복리=((c[-1] / c[0]) ** (1 / yrs) - 1) * 100, 최대낙폭=(eq / np.maximum.accumulate(eq) - 1).min() * 100,
                     최근2년=(h2[-1] / h2[0] - 1) * 100, 시작=f"{pd.to_datetime(dd.ts.iat[0], unit='s'):%Y-%m}")
    print("▶ 그냥 보유"); print(pd.DataFrame(bh).T.round(1).to_string())
    D = pd.DataFrame(rows, columns=["봉", "종목", "시기", "닿음", "거름망", "매도", "ts", "R", "pct"])
    key = ["닿음", "거름망", "매도"]
    for (tf, nm), g in D.groupby(["봉", "종목"], sort=False):
        A = g.groupby(key).agg(거래=("R", "size"), 승률=("R", lambda x: (x > 0).mean() * 100), 평균R=("R", "mean"), 평균수익률=("pct", "mean"), 합수익률=("pct", "sum"))
        p = g.pivot_table(index=key, columns="시기", values="pct", aggfunc="mean").add_prefix("평균%_")
        A = pd.concat([A, p], axis=1)
        print(f"\n▶ {tf} · {nm} — 상위 8 (1회 평균 R 순, 거래 5회+)")
        print(A[A.거래 >= 5].sort_values("평균R", ascending=False).head(8).round(2).to_string())


if __name__ == "__main__":
    main()
