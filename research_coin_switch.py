"""코인 1시간봉 — 상승장엔 '사다리(크게 먹기)', 하락장엔 '④ 일부 이익 실현(자주 이기기)'으로 바꾸기 · 업비트 5 · 바이낸스 5

매수(공통): 노란 선(3번+) 돌파 + 200선 위 + MACD 0선 위 & 시그널 위
장 판단(매수 시점, 전날까지 완성된 일봉): BTC 일봉 50>200 (큰 흐름) / BTC 종가 > 일봉 50일선
매도: 상승장 → 사다리 10→30→60 · 손절 4ATR / 하락장 → +2ATR 1/3 + 본전 · 손절 3ATR · 나머지 사다리
비교: 늘 사다리 · 늘 ④
"""
from __future__ import annotations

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
from research_coin_combo_1h import SETS, comp, mdd  # noqa: E402
from research_coin_improve import daily_flags  # noqa: E402
import research_coin_partial as P  # noqa: E402

sh = P.sh
LAD, FOUR = (4.0, None, 0, False), (3.0, 2.0, 1 / 3, True)


def main():
    pd.set_option("display.width", 250)
    now = time.time(); cut = now - 365 * 86400
    res = {}
    for setname, files in SETS.items():
        btc = pd.read_csv(files["BTC"])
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
            macd = (cs.ewm(span=12, adjust=False).mean() - cs.ewm(span=26, adjust=False).mean()).to_numpy()
            sg = pd.Series(macd).ewm(span=9, adjust=False).mean().to_numpy()
            with np.errstate(invalid="ignore"):
                sig = np.nan_to_num(((c > dv) & (pc <= sh(dv)) & (dt >= 3) & (c > m[200]) & (macd > 0) & (macd > sg)).astype(float)).astype(bool)
            b = btc.set_index("ts_utc").close.reindex(t).ffill().to_numpy()
            up_gc, up_50 = daily_flags(t, b)
            lad = [m[10], m[30], m[60]]
            V = {"늘 사다리": [(sig, LAD)], "늘 ④": [(sig, FOUR)],
                 "바꾸기: BTC 큰 흐름(50>200)": [(sig & up_gc, LAD), (sig & ~up_gc, FOUR)],
                 "바꾸기: BTC 일봉 50선 위": [(sig & up_50, LAD), (sig & ~up_50, FOUR)]}
            for vn, parts in V.items():
                for s_, X in parts:
                    for ei, pct in P.sim(o, h, l, c, atr, lad, s_, *X):
                        rows.append((coin, vn, int(t[ei]), pct))
        D = pd.DataFrame(rows, columns=["코인", "방식", "ts", "pct"])
        D["해"] = pd.to_datetime(D.ts, unit="s").dt.year
        coins = list(files)
        out = []
        for vn, g in D.groupby("방식", sort=False):
            g = g.sort_values("ts"); y = g[g.ts >= cut]
            rec = dict(방식=vn, 거래=len(g), 승률=(g.pct > 0).mean() * 100)
            for yy in (2023, 2024, 2025, 2026):
                rec[str(yy)] = np.mean([comp(g[(g.코인 == k) & (g.해 == yy)].pct) for k in coins])
            rec.update(전체=np.mean([comp(g[g.코인 == k].pct) for k in coins]), 낙폭=np.mean([mdd(g[g.코인 == k].pct) for k in coins]),
                       승률1y=(y.pct > 0).mean() * 100, 수익1y=np.mean([comp(y[y.코인 == k].pct) for k in coins]))
            out.append(rec)
        res[setname] = pd.DataFrame(out)
        print(f"\n▶ {setname}"); print(res[setname].round(1).to_string(index=False))


if __name__ == "__main__":
    main()
