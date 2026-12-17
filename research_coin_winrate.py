"""코인 1시간봉 — 승률 높이기 (사는 자리 × 파는 방식) · 업비트 5 · 바이낸스 5 (~4년, 이미 받아 둔 자료)

사는 자리 (신호 봉 종가 → 다음 봉 시가)
  돌파       : 노란 하락선(고점 3번+, 좌우 12·최근 480봉) 위로 종가 돌파 (지금 봇)
  돌파·200위 : + 종가 > 200선
  돌파·정배열: + 5>25>75
  돌파·RSI<75: + RSI5 < 75 (돌파 봉이 과열 아님)
  되돌림     : 돌파 뒤 48봉 안에 RSI5 < 30으로 눌렸지만 종가가 돌파 때 선 값 위 (선 위에서 버팀 확인 뒤 매수)
  되돌림·200위 / 되돌림·정배열(25>75)
  추세 눌림  : (노란 선 없이) 200선 위 & 25>75 & RSI5 < 20
파는 방식 (손절은 모두 ATR 기준)
  사다리     : 10→30→60선 · 손절 4ATR (지금)
  목표2·손2  : +2ATR 이익 실현 · 손절 2ATR
  목표3·손2  : +3ATR 이익 실현 · 손절 2ATR
  목표2·손3  : +2ATR 이익 실현 · 손절 3ATR
  절반+사다리: +2ATR에서 절반 팔고 손절을 본전으로 · 나머지는 사다리 10→30→60 · 처음 손절 3ATR
  본전+사다리: +1.5ATR 가면 손절을 본전으로 올리고 사다리 10→30→60 · 처음 손절 3ATR
  RSI70      : RSI5 > 70 마감이면 매도 · 손절 2ATR
  공통 최대 보유 240봉(10일) — 비용 한쪽 0.1% · 이김 = 비용 뺀 수익 > 0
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

COST = 0.001


def sh(a, k=1):
    return np.r_[np.full(k, np.nan), a[:-k]]


def sim(o, h, l, c, atr, r5, lad, sig, X, warm=1500):
    stop_m, tp_m, half, be_m, rule = X
    out, i, n = [], warm, len(c)
    while i < n - 1:
        if not sig[i] or not np.isfinite(atr[i]) or atr[i] <= 0:
            i += 1; continue
        ei, ep, a = i + 1, o[i + 1], atr[i]
        stop = ep - stop_m * a
        tp = ep + tp_m * a if tp_m else None
        parts, left, stage, j = [], 1.0, 0, ei
        while j < n and left > 0:
            if l[j] <= stop:                                         # 손절(또는 본전)
                parts.append((left, min(o[j], stop) if j > ei else stop)); left = 0; break
            if tp is not None and h[j] >= tp:                        # 목표 도달
                px = max(o[j], tp) if j > ei else tp
                if half and left == 1.0:
                    parts.append((0.5, px)); left = 0.5; stop = max(stop, ep); tp = None
                else:
                    parts.append((left, px)); left = 0; break
            if be_m and h[j] >= ep + be_m * a:
                stop = max(stop, ep)
            if j + 1 < n:
                ex = False
                if rule == "lad":
                    st = 0
                    while st + 1 < 3 and lad[st][j] >= lad[st + 1][j]:
                        st += 1
                    stage = max(stage, st)
                    ex = np.isfinite(lad[stage][j]) and c[j] < lad[stage][j]
                elif rule == "rsi":
                    ex = r5[j] > 70
                if ex or j - ei + 1 >= 240:
                    parts.append((left, o[j + 1])); left = 0; j += 1; break
            j += 1
        if left > 0:
            parts.append((left, c[-1])); j = n - 1
        ret = sum(w * (px / ep - 1) for w, px in parts) - 2 * COST
        out.append((ei, ret * 100))
        i = j + 1
    return out


XS = {"사다리(지금)": (4.0, None, False, None, "lad"), "목표2·손2": (2.0, 2.0, False, None, "none"), "목표3·손2": (2.0, 3.0, False, None, "none"),
      "목표2·손3": (3.0, 2.0, False, None, "none"), "절반+사다리": (3.0, 2.0, True, None, "lad"), "본전+사다리": (3.0, None, False, 1.5, "lad"),
      "RSI70": (2.0, None, False, None, "rsi")}


def main():
    pd.set_option("display.width", 260); pd.set_option("display.max_rows", 200)
    now = time.time()
    allres = {}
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
                   "되돌림": rt, "되돌림·200위": rt & a200, "되돌림·정배열": rt & al2, "추세 눌림": dip}
            lad = [m[10], m[30], m[60]]
            for (en, es), (xn, X) in itertools.product(ENT.items(), XS.items()):
                for ei, pct in sim(o, h, l, c, atr, r5, lad, es, X):
                    rows.append((coin, en, xn, int(t[ei]), pct))
        D = pd.DataFrame(rows, columns=["코인", "매수", "매도", "ts", "pct"])
        D["해"] = pd.to_datetime(D.ts, unit="s").dt.year
        coins = list(files)
        out = []
        for (en, xn), g in D.groupby(["매수", "매도"], sort=False):
            g = g.sort_values("ts")
            rec = dict(매수=en, 매도=xn, 거래=len(g), 승률=(g.pct > 0).mean() * 100, 평균이익=g.pct[g.pct > 0].mean(), 평균손실=g.pct[g.pct <= 0].mean())
            for y in (2023, 2024, 2025, 2026):
                rec[str(y)] = np.mean([comp(g[(g.코인 == k) & (g.해 == y)].pct) for k in coins])
            rec["최근1년"] = np.mean([comp(g[(g.코인 == k) & (g.ts >= now - 365 * 86400)].pct) for k in coins])
            rec["전체"] = np.mean([comp(g[g.코인 == k].pct) for k in coins])
            rec["낙폭"] = np.mean([mdd(g[g.코인 == k].pct) for k in coins])
            rec["해마다+"] = all(rec[str(y)] > 0 for y in (2023, 2024, 2025, 2026))
            out.append(rec)
        R = pd.DataFrame(out)
        allres[setname] = R
        print(f"\n################ {setname} — 승률 순 (수익률 = 코인 똑같이 나눈 복리 %)")
        print(R.sort_values("승률", ascending=False).round(1).to_string(index=False))
    a, b = allres["업비트"].set_index(["매수", "매도"]), allres["바이낸스"].set_index(["매수", "매도"])
    J = pd.DataFrame({"승률_업": a.승률, "승률_바": b.승률, "전체_업": a.전체, "전체_바": b.전체, "최근1년_업": a.최근1년, "최근1년_바": b.최근1년,
                      "낙폭_업": a.낙폭, "낙폭_바": b.낙폭, "거래_업": a.거래})
    J["승률평균"] = (J.승률_업 + J.승률_바) / 2
    good = J[(J.전체_업 > 0) & (J.전체_바 > 0)]
    print("\n################ 두 거래소 모두 전체 플러스 — 승률 순")
    print(good.sort_values("승률평균", ascending=False).round(1).to_string())


if __name__ == "__main__":
    main()
