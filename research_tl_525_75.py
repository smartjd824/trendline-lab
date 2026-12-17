"""노란 추세선 돌파 × 5>25>75 정배열 × 거래량 증가 — 선물 3종목 (나스닥·금·원유), 1시간봉(2024-07~) · 5분봉(2026-09~)

매수(신호 봉 종가 → 다음 봉 시가): 노란 하락선(고점 2번+ / 3번+) 위로 종가 돌파
  + 거름망: 없음 · 정배열(5>25>75) · 정배열+25·75선 상승(5봉 전보다 위) · 정배열+5·25·75 모두 상승 · 거래량(돌파 봉 ≥ 직전 20봉 평균 1.5배) · 정배열+거래량
매도: 25선 아래 마감 · 사다리(25→75선, 5>25 이후 25선, 25>75 이후 75선) — 비상 손절 2 ATR (5분봉은 최대 96봉)
노란 선: 1시간봉 좌우 12봉·최근 480봉 / 5분봉 좌우 6봉·최근 288봉
비용: 선물 엔진과 같음 (1틱씩 + 손절 1틱 + 마이크로 수수료) · R = 1.5 ATR · 앞 절반/뒤 절반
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
import futures_engine.engine as E  # noqa: E402

STORE = ROOT / "futures_out" / "futures" / "store"


def sh(a, k=1):
    return np.r_[np.full(k, np.nan), a[:-k]]


def sim(o, l, c, atr, sig, mode, lines, tick, mtv, comm, cap):
    res, i, n = [], 500, len(c)
    while i < n - 1:
        if not sig[i] or not np.isfinite(atr[i]) or atr[i] <= 0:
            i += 1; continue
        ei, ep, a = i + 1, o[i + 1], atr[i]
        stop, j, xp, hit, stage = ep - 2 * a, ei, None, False, 0
        while j < n:
            if l[j] <= stop:
                xp, hit = (min(o[j], stop) if j > ei else stop), True; break
            if j + 1 < n:
                if mode == "사다리" and lines[0][j] > lines[1][j]:
                    stage = 1
                ln = lines[stage][j] if mode == "사다리" else lines[0][j]
                if c[j] < ln or j - ei + 1 >= cap:
                    xp = o[j + 1]; j += 1; break
            j += 1
        if xp is None:
            xp, j = c[-1], n - 1
        ticks = (xp - ep) / tick - 2 - (1 if hit else 0)
        res.append((ei, (ticks * mtv - comm) / (1.5 * a / tick * mtv), (xp / ep - 1) * 100))
        i = j + 1
    return res


def main():
    pd.set_option("display.width", 240)
    rows = []
    for spec in E.FUTURES:
        safe = spec["symbol"].replace("=", "_")
        raw60 = pd.read_csv(STORE / "continuous" / f"{safe}_60m.csv")
        rolls = E.detect_rolls(spec, raw60, STORE, [])
        for tf, f, (k, L), cap in (("1시간봉", f"{safe}_60m.csv", (12, 480), 10**9), ("5분봉", f"{safe}_5m.csv.gz", (6, 288), 96)):
            raw = pd.read_csv(STORE / "continuous" / f)
            d, _ = E.apply_rolls(raw[["ts_utc", "open", "high", "low", "close", "volume"]], rolls)
            d = d.sort_values("ts_utc").reset_index(drop=True)
            o, h, l, c, v = (d[x].to_numpy(float) for x in ("open", "high", "low", "close", "volume"))
            ts = d.ts_utc.to_numpy(np.int64)
            pc = sh(c)
            atr = pd.Series(np.fmax(np.fmax(h - l, abs(h - pc)), abs(l - pc))).ewm(alpha=1 / 14, adjust=False).mean().to_numpy()
            cs = pd.Series(c)
            m5, m25, m75 = (cs.rolling(w).mean().to_numpy() for w in (5, 25, 75))
            dv, dt, _, _ = E.major_down_line(h, c, atr, k, L)
            with np.errstate(invalid="ignore", divide="ignore"):
                brk = np.nan_to_num(((c > dv) & (pc <= sh(dv))).astype(float)).astype(bool)
                al = np.nan_to_num(((m5 > m25) & (m25 > m75)).astype(float)).astype(bool)
                up = lambda m, k=5: np.nan_to_num((m > sh(m, k)).astype(float)).astype(bool)  # noqa: E731
                rise2 = al & up(m25) & up(m75)
                rise3 = rise2 & up(m5)
                vol = np.nan_to_num(v / pd.Series(v).rolling(20, min_periods=10).mean().shift(1).to_numpy()) >= 1.5
            mid = ts[len(ts) // 2]
            for tn, tm in (("2번+", dt >= 2), ("3번+", dt >= 3)):
                for fn, fm in (("없음", True), ("정배열", al), ("정배열+25·75 상승", rise2), ("정배열+5·25·75 상승", rise3), ("거래량", vol), ("정배열+거래량", al & vol)):
                    for xn in ("25선 이탈", "사다리"):
                        for ei, R, pct in sim(o, l, c, atr, brk & tm & fm, xn, [m25, m75], spec["tick"], spec["micro_tick_value"], spec["comm_micro"], cap):
                            rows.append(dict(봉=tf, 종목=spec["symbol"][:2], 닿음=tn, 거름망=fn, 매도=xn, R=R, pct=pct, 뒤=ts[ei] >= mid))
    D = pd.DataFrame(rows)
    key = ["봉", "닿음", "거름망", "매도"]
    A = D.groupby(key, sort=False).agg(거래=("R", "size"), 승률=("R", lambda x: (x > 0).mean() * 100), 평균R=("R", "mean"), 합R=("R", "sum"))
    A["앞"] = D[~D.뒤].groupby(key).R.mean()
    A["뒤"] = D[D.뒤].groupby(key).R.mean()
    per = D.groupby(key + ["종목"]).R.mean().unstack()
    A["NQ"], A["GC"], A["CL"] = per["NQ"], per["GC"], per["CL"]
    for tf in ("1시간봉", "5분봉"):
        print(f"\n▶ {tf}")
        print(A.loc[tf].round(2).to_string())


if __name__ == "__main__":
    main()
