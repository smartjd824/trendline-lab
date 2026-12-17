"""4시간봉 정배열 전략(신호+200선 위+MACD) — 매도 두 방식 자세히 비교: 사다리(손4) vs 1/3 이익 실현+본전(손3)"""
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
import research_ma_cross as M  # noqa: E402
from research_coin_combo_1h import comp, mdd  # noqa: E402

M.FILES.clear()
M.FILES.update({(ex, cn): ROOT / "research_out" / "h4" / f"{ex}_{cn}.csv" for ex in ("업비트", "바이낸스") for cn in ("BTC", "SOL")})
COST = 0.001


def sim(o, h, l, c, atr, lad, sig, stop_m, tp_m, frac, be, warm=1500):
    out, i, n = [], warm, len(c)
    while i < n - 1:
        if not sig[i] or not np.isfinite(atr[i]) or atr[i] <= 0:
            i += 1; continue
        ei, ep, a = i + 1, o[i + 1], atr[i]
        stop, tp = ep - stop_m * a, (ep + tp_m * a if tp_m else None)
        parts, left, stage, j, why = [], 1.0, 0, ei, ""
        while j < n and left > 0:
            if l[j] <= stop:
                parts.append((left, min(o[j], stop) if j > ei else stop)); left = 0; why = "본전 손절" if stop >= ep else "손절"; break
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
                    parts.append((left, o[j + 1])); left = 0; j += 1; why = "사다리"; break
            j += 1
        if left > 0:
            parts.append((left, c[-1])); j = n - 1; why = "보유 중"
        out.append((ei, (sum(w * (px / ep - 1) for w, px in parts) - 2 * COST) * 100, j - ei, why, len(parts) > 1 or why == ""))
        i = j + 1
    return out


def main():
    pd.set_option("display.width", 250)
    btc = {ex: pd.read_csv(M.FILES[(ex, "BTC")]).set_index("ts_utc").close for ex in ("업비트", "바이낸스")}
    rows = []
    for (ex, coin), f in M.FILES.items():
        F = M.prep(f, None if coin == "BTC" else btc[ex])
        o, h, l, c, atr, t, m = F["o"], F["h"], F["l"], F["c"], F["atr"], F["t"], F["m"]
        with np.errstate(invalid="ignore"):
            sig = F["ev"] & np.nan_to_num(((c > F["ma200"]) & (F["macd"] > 0) & (F["macd"] > F["sg"])).astype(float)).astype(bool)
        lad = [m[10], m[30], m[60]]
        for xn, X in (("사다리", (4.0, None, 0, False)), ("1/3+본전", (3.0, 2.0, 1 / 3, True))):
            for ei, pct, bars, why, _ in sim(o, h, l, c, atr, lad, sig, *X):
                rows.append(dict(거래소=ex, 코인=coin, 매도=xn, ts=int(t[ei]), 해=pd.to_datetime(t[ei], unit="s").year, pct=pct, 보유일=bars * 4 / 24, 이유=why))
    D = pd.DataFrame(rows)
    D.to_csv(ROOT / "research_out" / "ma_cross_exit_cmp.csv", index=False)
    out = []
    for (ex, coin, xn), g in D.groupby(["거래소", "코인", "매도"], sort=False):
        g = g.sort_values("ts"); p = g.pct.to_numpy()
        streak = mx = 0
        for x in p:
            streak = streak + 1 if x <= 0 else 0; mx = max(mx, streak)
        top2 = np.sort(p)[-2:]
        rest = np.sort(p)[:-2]
        rec = dict(거래소=ex, 코인=coin, 매도=xn, 거래=len(p), 승률=(p > 0).mean() * 100, 평균이익=p[p > 0].mean(), 평균손실=p[p <= 0].mean() if (p <= 0).any() else 0,
                   최대이익=p.max(), 최대손실=p.min(), 이익손실비=p[p > 0].sum() / max(1e-9, -p[p <= 0].sum()), 최대연패=mx, 평균보유일=g.보유일.mean(),
                   전체=comp(p), 큰거래2개빼면=comp(rest), 낙폭=mdd(p))
        for y in (2023, 2024, 2025, 2026):
            rec[str(y)] = comp(g[g.해 == y].pct)
        out.append(rec)
    R = pd.DataFrame(out)
    print(R.round(1).to_string(index=False))
    print("\n매도 이유 비율(%)")
    print((D.groupby(["매도", "이유"]).size() / D.groupby("매도").size() * 100).round(0).unstack().to_string())


if __name__ == "__main__":
    main()
