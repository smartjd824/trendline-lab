"""코인 1시간봉 — 최근 1년만으로 판단 (research_coin_winrate · research_coin_partial 의 모든 조합)
업비트 5 · 바이낸스 5 · 최근 365일에 들어간 거래만 · 승률 · 코인 똑같이 나눈 복리 % · 그 1년 안 최대 낙폭 · 플러스 코인 수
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
import research_coin_winrate as W  # noqa: E402
import research_coin_partial as P  # noqa: E402

sh = W.sh


def main():
    pd.set_option("display.width", 260); pd.set_option("display.max_rows", 200)
    cut = time.time() - 365 * 86400
    PX = {}
    for tp, fr, be in itertools.product((2.0, 3.0, 4.0), (1 / 3, 0.5), (True, False)):
        PX[f"+{tp:g}ATR {('1/3' if fr < 0.4 else '1/2')}{' 본전' if be else ''} 손3"] = (3.0, tp, fr, be)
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
            m = {w: cs.rolling(w).mean().to_numpy() for w in (5, 10, 25, 30, 60, 75, 200)}
            r5 = rsi(c, 5)
            with np.errstate(invalid="ignore"):
                brk = np.nan_to_num(((c > dv) & (pc <= sh(dv)) & (dt >= 3)).astype(float)).astype(bool)
                a200 = np.nan_to_num((c > m[200]).astype(float)).astype(bool)
                al = np.nan_to_num(((m[5] > m[25]) & (m[25] > m[75])).astype(float)).astype(bool)
                al2 = np.nan_to_num((m[25] > m[75]).astype(float)).astype(bool)
                lvl = pd.Series(np.where(brk, dv, np.nan)).ffill(limit=48).to_numpy()
                rt = np.nan_to_num(((r5 < 30) & (c > lvl)).astype(float)).astype(bool) & ~brk
                dip = a200 & al2 & (r5 < 20)
            ENT = {"돌파(지금)": brk, "돌파·200위": brk & a200, "돌파·정배열": brk & al, "돌파·RSI<75": brk & (r5 < 75),
                   "되돌림": rt, "되돌림·200위": rt & a200, "추세 눌림(RSI5<20)": dip}
            lad = [m[10], m[30], m[60]]
            for (en, es) in ENT.items():
                for xn, X in W.XS.items():
                    for ei, pct in W.sim(o, h, l, c, atr, r5, lad, es, X):
                        if t[ei] >= cut:
                            rows.append((coin, en, xn, int(t[ei]), pct))
                if en in ("돌파(지금)", "돌파·200위", "돌파·정배열"):
                    for xn, X in PX.items():
                        for ei, pct in P.sim(o, h, l, c, atr, lad, es, *X):
                            if t[ei] >= cut:
                                rows.append((coin, en, xn, int(t[ei]), pct))
        D = pd.DataFrame(rows, columns=["코인", "매수", "매도", "ts", "pct"])
        coins = list(files)
        out = []
        for (en, xn), g in D.groupby(["매수", "매도"], sort=False):
            g = g.sort_values("ts")
            per = [comp(g[g.코인 == k].pct) for k in coins]
            out.append(dict(매수=en, 매도=xn, 거래=len(g), 승률=(g.pct > 0).mean() * 100, 수익=np.mean(per),
                            낙폭=np.mean([mdd(g[g.코인 == k].pct) for k in coins]), 플러스=sum(x > 0 for x in per)))
        res[setname] = pd.DataFrame(out).set_index(["매수", "매도"])
    a, b = res["업비트"], res["바이낸스"]
    J = pd.DataFrame({"거래_업": a.거래, "승률_업": a.승률, "수익_업": a.수익, "낙폭_업": a.낙폭, "플러스_업": a.플러스,
                      "거래_바": b.거래, "승률_바": b.승률, "수익_바": b.수익, "낙폭_바": b.낙폭, "플러스_바": b.플러스})
    J["수익평균"] = (J.수익_업 + J.수익_바) / 2
    J["승률평균"] = (J.승률_업 + J.승률_바) / 2
    print("▶ 최근 1년 — 수익 순 (두 거래소 평균)")
    print(J.sort_values("수익평균", ascending=False).head(25).round(1).to_string())
    print("\n▶ 최근 1년 — 두 거래소 모두 플러스 중 승률 순")
    print(J[(J.수익_업 > 0) & (J.수익_바 > 0)].sort_values("승률평균", ascending=False).head(20).round(1).to_string())
    print("\n▶ 지금 규칙")
    print(J.loc[[("돌파(지금)", "사다리(지금)")]].round(1).to_string())


if __name__ == "__main__":
    main()
