"""코인 1시간봉 — '일부 먼저 이익 실현' 다듬기 (승률과 수익 사이 균형점 찾기) · 업비트 5 · 바이낸스 5

매수: 노란 선(3번+) 돌파 (지금) / 돌파 & 200선 위
매도: +N ATR에서 일부(1/3 · 1/2) 이익 실현 → 손절을 본전으로(또는 그대로) → 나머지는 사다리 10→30→60 · 처음 손절 3/4 ATR
비교: 지금(사다리 · 손절 4ATR)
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
from research_coin_combo_1h import SETS, comp, mdd  # noqa: E402

COST = 0.001


def sh(a, k=1):
    return np.r_[np.full(k, np.nan), a[:-k]]


def sim(o, h, l, c, atr, lad, sig, stop_m, tp_m, frac, be, warm=1500):
    out, i, n = [], warm, len(c)
    while i < n - 1:
        if not sig[i] or not np.isfinite(atr[i]) or atr[i] <= 0:
            i += 1; continue
        ei, ep, a = i + 1, o[i + 1], atr[i]
        stop, tp = ep - stop_m * a, (ep + tp_m * a if tp_m else None)
        parts, left, stage, j = [], 1.0, 0, ei
        while j < n and left > 0:
            if l[j] <= stop:
                parts.append((left, min(o[j], stop) if j > ei else stop)); left = 0; break
            if tp is not None and h[j] >= tp:
                parts.append((frac, max(o[j], tp) if j > ei else tp)); left -= frac; tp = None
                if be:
                    stop = max(stop, ep)
            if j + 1 < n:
                st = 0
                while st + 1 < 3 and lad[st][j] >= lad[st + 1][j]:
                    st += 1
                stage = max(stage, st)
                if (np.isfinite(lad[stage][j]) and c[j] < lad[stage][j]) or j - ei + 1 >= 240:
                    parts.append((left, o[j + 1])); left = 0; j += 1; break
            j += 1
        if left > 0:
            parts.append((left, c[-1])); j = n - 1
        out.append((ei, (sum(w * (px / ep - 1) for w, px in parts) - 2 * COST) * 100))
        i = j + 1
    return out


def main():
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 200)
    now = time.time()
    XS = {"지금(사다리·손4)": (4.0, None, 0, False)}
    for tp, fr, be, sm in itertools.product((2.0, 3.0, 4.0), (1 / 3, 0.5), (True, False), (3.0, 4.0)):
        XS[f"+{tp:g}ATR {('1/3' if fr < 0.4 else '1/2')} · {'본전' if be else '손절 그대로'} · 손{sm:g}"] = (sm, tp, fr, be)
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
            with np.errstate(invalid="ignore"):
                brk = np.nan_to_num(((c > dv) & (pc <= sh(dv)) & (dt >= 3)).astype(float)).astype(bool)
                a200 = np.nan_to_num((c > m[200]).astype(float)).astype(bool)
            for (en, es), (xn, X) in itertools.product((("돌파", brk), ("돌파·200위", brk & a200)), XS.items()):
                for ei, pct in sim(o, h, l, c, atr, [m[10], m[30], m[60]], es, *X):
                    rows.append((coin, en, xn, int(t[ei]), pct))
        D = pd.DataFrame(rows, columns=["코인", "매수", "매도", "ts", "pct"])
        coins = list(files)
        out = []
        for (en, xn), g in D.groupby(["매수", "매도"], sort=False):
            g = g.sort_values("ts")
            out.append(dict(매수=en, 매도=xn, 거래=len(g), 승률=(g.pct > 0).mean() * 100,
                            최근1년=np.mean([comp(g[(g.코인 == k) & (g.ts >= now - 365 * 86400)].pct) for k in coins]),
                            전체=np.mean([comp(g[g.코인 == k].pct) for k in coins]), 낙폭=np.mean([mdd(g[g.코인 == k].pct) for k in coins])))
        res[setname] = pd.DataFrame(out).set_index(["매수", "매도"])
    a, b = res["업비트"], res["바이낸스"]
    J = pd.DataFrame({"승률_업": a.승률, "승률_바": b.승률, "전체_업": a.전체, "전체_바": b.전체, "1년_업": a.최근1년, "1년_바": b.최근1년,
                      "낙폭_업": a.낙폭, "낙폭_바": b.낙폭, "거래_업": a.거래})
    J["승률평균"] = (J.승률_업 + J.승률_바) / 2
    J["전체평균"] = (J.전체_업 + J.전체_바) / 2
    print(J.sort_values("전체평균", ascending=False).round(1).to_string())


if __name__ == "__main__":
    main()
