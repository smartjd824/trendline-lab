"""주식 1시간봉 3단계 — 1단계에서 찾은 '과열 아닌 신호' · '노란 선 3번+ 돌파'를 매매 규칙으로
과열 아님 = RSI14 < 70 & 60선과 거리 < 2 ATR · MACD 시그널 아래(아직 덜 달아오름) 변형 · 노란 선 3번+ 돌파 24봉 안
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
from research_coin_combo_1h import comp, mdd  # noqa: E402
from research_stock_ma_cross import STOCKS, LADX, FOURX, sim  # noqa: E402
from research_stock_ma_cross_1h import build, load_idx  # noqa: E402


def main():
    pd.set_option("display.width", 260)
    idx = load_idx()
    data = {nm: build(sym, idx) for sym, nm in STOCKS.items()}
    rows, holds = [], {}
    for nm, F in data.items():
        o, h, l, c, atr, t, m, ev, up = (F[k] for k in ("o", "h", "l", "c", "atr", "t", "m", "ev", "up"))
        with np.errstate(invalid="ignore"):
            cool = np.nan_to_num(((F["RSI14"] < 70) & (F["거리60"] < 2)).astype(float)).astype(bool)
            low_macd = ~F["MACD시그널위"]
        y3 = F["노란선3돌파_24봉"]
        ENT = {"신호만": ev, "신호+과열 아님": ev & cool, "신호+과열 아님+MACD 시그널 아래": ev & cool & low_macd,
               "신호+노란 선 3번+ 돌파(24봉)": ev & y3, "신호+노란 선 3번+ +과열 아님": ev & y3 & cool,
               "신호+과열 아님+지수 50위": ev & cool & up, "신호+노란 선 3번+ +지수 50위": ev & y3 & up}
        lad = [m[10], m[30], m[60]]
        for en, es in ENT.items():
            for xn, parts in {"장세 바꾸기": [(es & up, LADX), (es & ~up, FOURX)], "사다리": [(es, LADX)], "1/3+본전": [(es, FOURX)]}.items():
                for s_, X in parts:
                    for ei, pct in sim(o, h, l, c, atr, lad, s_, *X, F["cost"], 300):
                        rows.append(dict(종목=nm, 매수=en, 매도=xn, ts=int(t[ei]), pct=pct))
        holds[nm] = (c[-1] / c[300] - 1) * 100
    D = pd.DataFrame(rows)
    mid_t = np.median(D.ts)
    out = []
    for (en, xn), g in D.groupby(["매수", "매도"], sort=False):
        per = [comp(g[g.종목 == s].sort_values("ts").pct) for s in data]
        pf = [comp(g[(g.종목 == s) & (g.ts < mid_t)].sort_values("ts").pct) for s in data]
        pb = [comp(g[(g.종목 == s) & (g.ts >= mid_t)].sort_values("ts").pct) for s in data]
        out.append(dict(매수=en, 매도=xn, 거래=len(g), 승률=(g.pct > 0).mean() * 100, 평균1회=g.pct.mean(), 종목평균=np.mean(per),
                        앞=np.mean(pf), 뒤=np.mean(pb), 플러스종목=sum(x > 0 for x in per), 낙폭=np.mean([mdd(g[g.종목 == s].sort_values("ts").pct) for s in data])))
    print(f"그냥 보유 종목 평균 {np.mean(list(holds.values())):+.0f}%")
    print(pd.DataFrame(out).sort_values("평균1회", ascending=False).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
