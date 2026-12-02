"""선물 3종목: 최근 기간을 떼어 두고 골든크로스 매수 평가 (승률 포함).

일봉: 학습 2018-03~2024-11 / 시험 2024-12~2026-11 (월물 교체 보정 없음 — 일봉은 정확히 알 수 없음)
1시간봉: 학습 2024-07~2025-11 / 시험 2025-12~2026-11 (월물 교체 보정)
공통: 신호 종가 판단 → 다음 봉 시가 매수, 처음 손절 1.5 ATR, 손절 우선·갭은 시가, 비용 = 미끄러짐 1틱씩(+손절 1틱) + 수수료
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from futures_engine.engine import FUTURES, apply_rolls, detect_rolls, yahoo_history  # noqa: E402

ENTRIES = ["지금 규칙(기울기)", "골든크로스 임박", "골든크로스 발생", "임박 또는 기울기", "발생 또는 기울기", "정배열 5>20>40"]
EXITS = ["기울기 꺾임", "반반(기울기+200선)", "20선 3봉 이탈", "50선 2봉 이탈"]
SPLITS = {"일봉": "2024-12-01", "1시간봉": "2025-12-01"}


def feats(df: pd.DataFrame) -> dict:
    c = df["close"].astype(float)
    F = {k: df[k].to_numpy(float) for k in ("open", "high", "low", "close")}
    for w in (5, 20, 40, 50, 200):
        F[f"ma{w}"] = c.rolling(w, min_periods=w).mean().to_numpy()
    pc = c.shift(1)
    tr = pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()], axis=1).max(axis=1)
    F["atr"] = tr.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean().to_numpy()
    d = c.diff()
    g = d.clip(lower=0).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    l_ = (-d).clip(lower=0).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    F["rsi"] = (100 - 100 / (1 + g / l_.replace(0, np.nan))).fillna(100).to_numpy()
    m20, m200 = F["ma20"], F["ma200"]
    F["s20"] = (m20 - np.r_[np.full(3, np.nan), m20[:-3]]) / F["atr"]
    F["m200chg"] = (m200 / np.r_[np.full(10, np.nan), m200[:-10]] - 1) * 100
    F["t"] = df["ts_utc"].to_numpy(np.int64)
    return F


def entry_sig(F: dict, name: str) -> np.ndarray:
    c, m5, m20, m40, m200, atr, s20, rsi, m2c = (F[k] for k in ("close", "ma5", "ma20", "ma40", "ma200", "atr", "s20", "rsi", "m200chg"))
    sp = np.r_[np.nan, s20[:-1]]
    ok = np.isfinite(m200) & np.isfinite(s20) & np.isfinite(sp) & np.isfinite(m2c)
    slope = ok & (sp <= 0) & (s20 > 0) & (c > m200) & (m2c >= 0) & (rsi >= 50)
    gap = (m40 - m20) / atr
    g1, g2, g3 = (np.r_[np.full(k, np.nan), gap[:-k]] for k in (1, 2, 3))
    imm = ok & (c > m200) & (m20 < m40) & (gap <= 0.25) & (gap < g1) & (g1 < g2) & (g2 < g3) & (s20 > 0)
    imm = imm & ~np.r_[False, imm[:-1]]
    pm20, pm40 = np.r_[np.nan, m20[:-1]], np.r_[np.nan, m40[:-1]]
    gc = ok & (c > m200) & (pm20 <= pm40) & (m20 > m40)
    order = ok & (m5 > m20) & (m20 > m40) & (s20 > 0) & (c > m200) & (m2c >= 0)
    order = order & ~np.r_[False, order[:-1]]
    return {ENTRIES[0]: slope, ENTRIES[1]: imm, ENTRIES[2]: gc, ENTRIES[3]: imm | slope,
            ENTRIES[4]: gc | slope, ENTRIES[5]: order}[name]


def simulate(F: dict, spec: dict, sig: np.ndarray, exit_: str) -> list[dict]:
    o, h, l, c, atr, s20, m20, m50, m200 = (F[k] for k in ("open", "high", "low", "close", "atr", "s20", "ma20", "ma50", "ma200"))
    tick, tv, mtv, comm, mcomm = spec["tick"], spec["tick_value"], spec["micro_tick_value"], spec["comm_std"], spec["comm_micro"]
    n = len(c)
    out = []
    i = 205
    half = exit_.startswith("반반")
    while i < n - 1:
        if not sig[i]:
            i += 1
            continue
        ei, ep = i + 1, o[i + 1]
        risk = max((atr[i] if np.isfinite(atr[i]) else ep * 0.01) * 1.5, tick * 5)
        stop = ep - risk
        units = ["A", "B"] if half else ["A"]
        res = {}
        pend: list[str] = []
        below20 = below50 = 0
        was_pos = bool(s20[ei] > 0) if np.isfinite(s20[ei]) else False
        j = ei
        while j < n and len(res) < len(units):
            if pend:
                for u in pend:
                    res[u] = (o[j], False, j)
                pend = []
            opn = [u for u in units if u not in res]
            if not opn:
                break
            if j > ei and o[j] <= stop:
                for u in opn:
                    res[u] = (o[j], True, j)
                break
            if l[j] <= stop:
                for u in opn:
                    res[u] = (stop, True, j)
                break
            if j + 1 < n:
                if s20[j] > 0:
                    was_pos = True
                bend = was_pos and s20[j] < 0
                below20 = below20 + 1 if c[j] < m20[j] else 0
                below50 = below50 + 1 if c[j] < m50[j] else 0
                for u in opn:
                    if exit_ == "기울기 꺾임" and bend:
                        pend.append(u)
                    elif half and u == "A" and bend:
                        pend.append(u)
                    elif half and u == "B" and c[j] < m200[j]:
                        pend.append(u)
                    elif exit_ == "20선 3봉 이탈" and below20 >= 3:
                        pend.append(u)
                    elif exit_ == "50선 2봉 이탈" and below50 >= 2:
                        pend.append(u)
            j += 1
        last = n - 1
        for u in units:
            if u not in res:
                res[u] = (c[last], False, last)
        rs, us = [], []
        for u in units:
            px, sh, _ = res[u]
            ticks = (px - ep) / tick - 2 - (1 if sh else 0)
            rs.append((ticks * tv - comm) / (risk / tick * tv))
            us.append(ticks * mtv - mcomm)
        out.append(dict(t=int(F["t"][ei]), r=float(np.mean(rs)), usd=float(np.sum(us))))
        i = max(res[u][2] for u in units)
    return out


def summ(tr: list[dict]) -> dict:
    if not tr:
        return dict(n=0, win=np.nan, r=np.nan, usd=0.0, dd=0.0)
    r = np.array([x["r"] for x in tr]); u = np.array([x["usd"] for x in tr])
    cum = np.cumsum(u)
    return dict(n=len(r), win=float(np.mean(u > 0) * 100), r=float(r.mean()), usd=float(u.sum()),
                dd=float(np.max(np.maximum.accumulate(np.r_[0, cum]) - np.r_[0, cum])))


def load(tf: str) -> dict[str, dict]:
    store = ROOT / "research_out" / "fstore"
    store.mkdir(parents=True, exist_ok=True)
    out = {}
    for spec in FUTURES:
        if tf == "1시간봉":
            raw = yahoo_history(spec["symbol"], "730d", "60m").iloc[:-1]
            raw, _ = apply_rolls(raw, detect_rolls(spec, raw, store, []))
        else:
            raw = yahoo_history(spec["symbol"], "10y", "1d").iloc[:-1]
            raw = raw[raw["ts_utc"] >= int(pd.Timestamp("2017-06-01", tz="UTC").timestamp())].reset_index(drop=True)
        out[spec["code"]] = dict(spec=spec, F=feats(raw))
    return out


def main() -> None:
    pd.set_option("display.width", 250)
    for tf, split in SPLITS.items():
        t_split = int(pd.Timestamp(split, tz="Asia/Seoul").timestamp())
        data = load(tf)
        rows = []
        for en, ex in itertools.product(ENTRIES, EXITS):
            rec = dict(매수=en, 매도=ex)
            pa, pb = [], []
            for code, d in data.items():
                tr = simulate(d["F"], d["spec"], entry_sig(d["F"], en), ex)
                a = [x for x in tr if x["t"] < t_split]
                b = [x for x in tr if x["t"] >= t_split]
                sa, sb = summ(a), summ(b)
                rec[f"{code}_학습R"], rec[f"{code}_시험R"], rec[f"{code}_시험$"] = sa["r"], sb["r"], sb["usd"]
                pa += a; pb += b
            sa, sb = summ(pa), summ(pb)
            rec.update(학습_거래=sa["n"], 학습_승률=sa["win"], 학습_R=sa["r"], 학습_달러=sa["usd"],
                       시험_거래=sb["n"], 시험_승률=sb["win"], 시험_R=sb["r"], 시험_달러=sb["usd"], 시험_최대손실=sb["dd"])
            rows.append(rec)
        R = pd.DataFrame(rows)
        R.to_csv(ROOT / "research_out" / f"futures_holdout_{tf}.csv", index=False)
        print(f"\n################ {tf} (학습 ~{split} 전 / 시험 {split}~) ################")
        cur = R[(R.매수 == ENTRIES[0]) & (R.매도 == ("반반(기울기+200선)"))].iloc[0]
        best_tr = R.sort_values("학습_R", ascending=False).iloc[0]
        gcR = R[R.매수.str.contains("골든")]
        best_gc = gcR.sort_values("학습_R", ascending=False).iloc[0]
        cols = ["매수", "매도", "학습_거래", "학습_승률", "학습_R", "시험_거래", "시험_승률", "시험_R", "시험_달러", "시험_최대손실", "CL_시험R", "GC_시험R", "NQ_시험R"]
        show = pd.DataFrame([cur, best_gc, best_tr])
        show.insert(0, "구분", ["지금 규칙", "학습 1위 골든크로스", "학습 1위 전체"])
        print(show[["구분"] + cols].round(2).to_string(index=False))
        print("\n  매수별 평균 (매도 4가지 평균):")
        print(R.groupby("매수")[["학습_승률", "학습_R", "시험_승률", "시험_R", "시험_달러"]].mean().round(2).sort_values("시험_R", ascending=False).to_string())
        print("\n  매도별 평균 (매수 6가지 평균):")
        print(R.groupby("매도")[["학습_승률", "학습_R", "시험_승률", "시험_R", "시험_달러"]].mean().round(2).sort_values("시험_R", ascending=False).to_string())
        print(f"\n  학습 R 순위와 시험 R 순위의 상관: {R[['학습_R', '시험_R']].corr(method='spearman').iloc[0, 1]:+.2f}  (+면 학습 때 좋은 규칙이 시험 때도 좋음)")


if __name__ == "__main__":
    main()
