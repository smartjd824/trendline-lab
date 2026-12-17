"""코인 1시간봉 — RSI 상승 · MACD 0선 위 상승 조건 더하기 · 업비트 5 · 바이낸스 5 (~4년 + 최근 1년)

매수 바탕: 노란 선(3번+) 돌파 / 돌파 & 200선 위
더하는 조건: 없음 · RSI14 상승(3봉 전보다 위) · RSI14<50 & 상승 (낮은 자리에서 돌아서는 중) · RSI14 30~50 & 상승 · 지난 6봉 안에 RSI14<50 & 상승
             · MACD>0 · MACD>0 & 상승 · MACD>0 & 시그널 위 · MACD>0&상승 + RSI14<50&상승 (두 조건 함께)
매도: 사다리(지금, 손4) · ④ +2ATR 1/3 본전 손3 · ③ +3ATR 1/3 본전 손3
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
from research_coin_combo_1h import SETS, comp, mdd  # noqa: E402
import research_coin_partial as P  # noqa: E402

sh = P.sh
XS = {"사다리(지금)": (4.0, None, 0, False), "④ +2ATR 1/3 본전": (3.0, 2.0, 1 / 3, True), "③ +3ATR 1/3 본전": (3.0, 3.0, 1 / 3, True)}


def main():
    pd.set_option("display.width", 270); pd.set_option("display.max_rows", 200)
    now = time.time(); cut = now - 365 * 86400
    res = {}
    for setname, files in SETS.items():
        rows = []
        for coin, f in files.items():
            d = pd.read_csv(f)
            o, h, l, c = (d[k].to_numpy(float) for k in ("open", "high", "low", "close"))
            t = d.ts_utc.to_numpy(np.int64)
            pc = sh(c)
            atr = pd.Series(np.fmax(np.fmax(h - l, np.abs(h - pc)), np.abs(l - pc))).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean().to_numpy()
            dv, dt, _, _ = E.major_down_line(h, c, atr)
            cs = pd.Series(c)
            m = {w: cs.rolling(w).mean().to_numpy() for w in (10, 30, 60, 200)}
            r14, r5 = rsi(c, 14), rsi(c, 5)
            macd = (cs.ewm(span=12, adjust=False).mean() - cs.ewm(span=26, adjust=False).mean()).to_numpy()
            sig9 = pd.Series(macd).ewm(span=9, adjust=False).mean().to_numpy()
            nz = lambda x: np.nan_to_num(np.asarray(x, float)).astype(bool)  # noqa: E731
            with np.errstate(invalid="ignore"):
                brk = nz((c > dv) & (pc <= sh(dv)) & (dt >= 3))
                a200 = nz(c > m[200])
                r_up = r14 > sh(r14, 3)
                m_up = (macd > 0) & (macd > sh(macd))
                F = {"없음": np.ones(len(c), bool), "RSI14 상승": nz(r_up), "RSI14<50&상승": nz((r14 < 50) & r_up),
                     "RSI14 30~50&상승": nz((r14 >= 30) & (r14 < 50) & r_up), "RSI14<50 (지난 6봉 안)&상승": nz((pd.Series(r14).rolling(6).min().to_numpy() < 50) & r_up),
                     "MACD>0": nz(macd > 0), "MACD>0&상승": nz(m_up), "MACD>0&시그널 위": nz((macd > 0) & (macd > sig9)),
                     "MACD>0&상승+RSI14<50&상승": nz(m_up & (r14 < 50) & r_up),
                     "MACD>0&상승+RSI14<50(6봉 안)&상승": nz(m_up & (pd.Series(r14).rolling(6).min().to_numpy() < 50) & r_up)}
            lad = [m[10], m[30], m[60]]
            for (bn, bs), (fn, fs), (xn, X) in itertools.product((("돌파", brk), ("돌파·200위", brk & a200)), F.items(), XS.items()):
                for ei, pct in P.sim(o, h, l, c, atr, lad, bs & fs, *X):
                    rows.append((coin, bn, fn, xn, int(t[ei]), pct))
        D = pd.DataFrame(rows, columns=["코인", "바탕", "조건", "매도", "ts", "pct"])
        coins = list(files)
        out = []
        for key, g in D.groupby(["바탕", "조건", "매도"], sort=False):
            g = g.sort_values("ts"); y = g[g.ts >= cut]
            out.append(dict(바탕=key[0], 조건=key[1], 매도=key[2], 거래=len(g), 승률=(g.pct > 0).mean() * 100,
                            전체=np.mean([comp(g[g.코인 == k].pct) for k in coins]), 낙폭=np.mean([mdd(g[g.코인 == k].pct) for k in coins]),
                            거래1y=len(y), 승률1y=(y.pct > 0).mean() * 100 if len(y) else np.nan,
                            수익1y=np.mean([comp(y[y.코인 == k].pct) for k in coins]), 낙폭1y=np.mean([mdd(y[y.코인 == k].pct) for k in coins])))
        res[setname] = pd.DataFrame(out).set_index(["바탕", "조건", "매도"])
    a, b = res["업비트"], res["바이낸스"]
    J = pd.DataFrame({"승률_업": a.승률, "승률_바": b.승률, "전체_업": a.전체, "전체_바": b.전체, "낙폭_업": a.낙폭, "낙폭_바": b.낙폭,
                      "1y승률_업": a.승률1y, "1y승률_바": b.승률1y, "1y수익_업": a.수익1y, "1y수익_바": b.수익1y, "1y낙폭_업": a.낙폭1y, "1y낙폭_바": b.낙폭1y,
                      "거래_업": a.거래})
    for xn in XS:
        print(f"\n▶ 매도: {xn}")
        print(J.xs(xn, level="매도").round(1).to_string())


if __name__ == "__main__":
    main()
