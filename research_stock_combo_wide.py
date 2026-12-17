"""노란 선 조합 — 종목 넓혀서 (미국 30 · 코스피 30 · 코스닥 20, 사이트 종목 중 최근 거래대금 상위)
research_stock_combo 와 같은 규칙 · 1시간봉(야후 최근 2년) + 일봉(2020~)
'새 종목만' = 지난번 대표 14종목을 뺀 결과 (지난번 결론이 우연인지 확인)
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
from research_stock_combo import KR, US, run  # noqa: E402
from backend.rotation import COST  # noqa: E402

OLD = set(US + KR)
N = {"US": 30, "KOSPI": 30, "KOSDAQ": 20}


def main():
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 100)
    from config import ASSETS
    from strategy_lab import build_indicator_map
    ind = build_indicator_map()
    pick = {}
    for mk, n in N.items():
        cand = []
        for a in ASSETS:
            if a["market"] != mk or a["symbol"] not in ind:
                continue
            d = ind[a["symbol"]].dropna(subset=["close"])
            if len(d) < 600:
                continue
            tv = float((d.close * d.volume).tail(60).median())
            cand.append((tv, a["symbol"]))
        pick[mk] = [s for _, s in sorted(cand, reverse=True)[:n]]
        print(mk, len(pick[mk]), "종목 · 새 종목", sum(s not in OLD for s in pick[mk]), flush=True)
    rows = []
    for mk, syms in pick.items():
        cost = COST[mk]
        for sym in syms:
            dd = ind[sym].dropna(subset=["open", "high", "low", "close"])
            dclose = pd.Series(dd.close.to_numpy(float), index=pd.to_datetime(dd.date).dt.normalize())
            dfd = pd.DataFrame({"ts": pd.to_datetime(dd.date).to_numpy().astype("datetime64[s]").astype(np.int64), "open": dd.open.to_numpy(float),
                                "high": dd.high.to_numpy(float), "low": dd.low.to_numpy(float), "close": dd.close.to_numpy(float), "volume": dd.volume.to_numpy(float)})
            for x in run(dfd, dclose, 5, 250, cost, 260):
                if x[3] >= pd.Timestamp("2020-01-01").timestamp():
                    rows.append(("일봉", mk, sym, sym not in OLD) + x)
            try:
                y = yf.download(sym, period="730d", interval="1h", progress=False, auto_adjust=True)
                y.columns = [q[0] if isinstance(q, tuple) else q for q in y.columns]
                y = y.dropna()
                if len(y) < 1500:
                    continue
                dfh = pd.DataFrame({"ts": y.index.tz_convert("UTC").as_unit("s").astype("int64"), "open": y.Open.to_numpy(), "high": y.High.to_numpy(),
                                    "low": y.Low.to_numpy(), "close": y.Close.to_numpy(), "volume": y.Volume.to_numpy(float)})
                for x in run(dfh, dclose, 12, 480, cost, 500):
                    rows.append(("1시간봉", mk, sym, sym not in OLD) + x)
            except Exception as exc:  # noqa: BLE001
                print(sym, "1시간봉 실패", exc)
        print(mk, "완료", flush=True)
    D = pd.DataFrame(rows, columns=["봉", "시장", "종목", "새", "닿음", "거름망", "매도", "ts", "R", "pct"])
    D.to_csv(ROOT / "research_out" / "stock_combo_wide.csv", index=False)
    key = ["닿음", "거름망", "매도"]
    show = [("3번+", "없음", "사다리10-30-60·4ATR"), ("3번+", "정배열", "사다리10-30-60·4ATR"), ("3번+", "큰 흐름+정배열", "사다리10-30-60·4ATR"),
            ("3번+", "큰 흐름", "사다리10-30-60·4ATR"), ("3번+", "정배열+상승", "사다리10-30-60·4ATR"), ("3번+", "정배열", "사다리25→75·2ATR"),
            ("3번+", "없음", "사다리25→75·2ATR"), ("2번+", "없음", "사다리10-30-60·4ATR"), ("2번+", "정배열", "사다리10-30-60·4ATR"),
            ("2번+", "큰 흐름+정배열", "사다리10-30-60·4ATR"), ("2번+", "큰 흐름+정배열", "사다리25→75·2ATR"), ("2번+", "없음", "사다리25→75·2ATR")]
    for (tf, mk), g in D.groupby(["봉", "시장"], sort=False):
        mid = g.ts.median()
        A = g.groupby(key).agg(거래=("R", "size"), 승률=("R", lambda x: (x > 0).mean() * 100), 평균R=("R", "mean"), 평균수익률=("pct", "mean"))
        A["앞"] = g[g.ts < mid].groupby(key).R.mean()
        A["뒤"] = g[g.ts >= mid].groupby(key).R.mean()
        nw = g[g.새]
        A["새종목_거래"] = nw.groupby(key).R.size()
        A["새종목_평균R"] = nw.groupby(key).R.mean()
        per = g.groupby(key + ["종목"]).R.mean().unstack()
        A["플러스종목"] = (per > 0).sum(axis=1).astype(str) + "/" + per.notna().sum(axis=1).astype(str)
        A["세기준+"] = (A.앞 > 0) & (A.뒤 > 0) & (A.새종목_평균R > 0)
        print(f"\n▶ {tf} · {mk} ({g.종목.nunique()}종목) — 전체 24조합 중 앞·뒤·새 종목 모두 플러스 {int(A['세기준+'].sum())}개 · 1회 평균 상위 8")
        print(A.sort_values("평균R", ascending=False).head(8).round(2).to_string())
        print("  주요 조합:")
        print(A.reindex(show).round(2).to_string())


if __name__ == "__main__":
    main()
