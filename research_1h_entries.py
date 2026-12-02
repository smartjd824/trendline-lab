"""1시간봉 매수 신호 비교 — 주식 전 종목(약 2년) + 선물 3종목.

신호 (그 봉 종가로 판단 → 다음 봉 시가 매수, 조건이 '새로 생긴 봉'에서만 1번)
  ① 200선 근처(±1 ATR) + 5>40>20
  ② 200선 근처(±1 ATR) + 5>20>40
  ③ 골든크로스 임박: 종가>200선, 20선<40선, 간격 ≤ 0.25 ATR, 간격 3봉 연속 좁혀짐, 20선 기울기 상승
  ④ 골든크로스 발생: 종가>200선, 20선이 40선 상향 돌파
  ⑤ 지금 선물 규칙: 20선 기울기 상승 전환 + 200선 위·평평/상승 + RSI≥50
매도: 20선 기울기 꺾임(상승하던 20선이 하락으로) → 다음 봉 시가. 손절 없음. 비용 반영.
"""

from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from futures_engine.engine import FUTURES, apply_rolls, detect_rolls, yahoo_history  # noqa: E402

CACHE = ROOT / "research_out" / "h1"
COST = {"KOSPI": 0.0025, "KOSDAQ": 0.0025, "US": 0.0010, "CRYPTO": 0.0015}
SIGS = ["① 200근처+5>40>20", "② 200근처+5>20>40", "③ 골든크로스 임박", "④ 골든크로스 발생", "⑤ 지금 규칙(기울기)"]
H = (20, 60, 120)


def fetch(sym: str) -> pd.DataFrame:
    p = CACHE / f"{sym.replace('=', '_').replace('^', '_')}.csv"
    if p.exists() and time.time() - p.stat().st_mtime < 86400:
        return pd.read_csv(p)
    df = yahoo_history(sym, "730d", "60m")
    if not df.empty:
        df = df.iloc[:-1]   # 마지막(진행 중일 수 있는) 봉 제외
        df.to_csv(p, index=False)
    return df


def feats(df: pd.DataFrame) -> dict:
    c = df["close"].astype(float)
    F = {k: df[k].to_numpy(float) for k in ("open", "high", "low", "close")}
    for w in (5, 20, 40, 200):
        F[f"ma{w}"] = c.rolling(w, min_periods=w).mean().to_numpy()
    pc = c.shift(1)
    tr = pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()], axis=1).max(axis=1)
    F["atr"] = tr.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean().to_numpy()
    d = c.diff()
    g = d.clip(lower=0).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    l_ = (-d).clip(lower=0).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    F["rsi"] = (100 - 100 / (1 + g / l_.replace(0, np.nan))).fillna(100).to_numpy()
    m20 = F["ma20"]
    F["s20"] = (m20 - np.r_[np.full(3, np.nan), m20[:-3]]) / F["atr"]
    m200 = F["ma200"]
    F["m200chg"] = (m200 / np.r_[np.full(10, np.nan), m200[:-10]] - 1) * 100
    F["t"] = df["ts_utc"].to_numpy(np.int64)
    return F


def first(x: np.ndarray) -> np.ndarray:
    """조건이 새로 생긴 봉만 True."""
    return x & ~np.r_[False, x[:-1]]


def signals(F: dict) -> dict[str, np.ndarray]:
    c, m5, m20, m40, m200, atr, s20, rsi, m2c = (F[k] for k in ("close", "ma5", "ma20", "ma40", "ma200", "atr", "s20", "rsi", "m200chg"))
    ok = np.isfinite(m200) & np.isfinite(atr) & np.isfinite(s20) & np.isfinite(m2c)
    near = ok & (np.abs(c - m200) <= atr)
    gap = (m40 - m20) / atr
    gp1, gp2, gp3 = (np.r_[np.full(k, np.nan), gap[:-k]] for k in (1, 2, 3))
    imminent = ok & (c > m200) & (m20 < m40) & (gap <= 0.25) & (gap < gp1) & (gp1 < gp2) & (gp2 < gp3) & (s20 > 0)
    pm20, pm40 = np.r_[np.nan, m20[:-1]], np.r_[np.nan, m40[:-1]]
    gc = ok & (c > m200) & (pm20 <= pm40) & (m20 > m40)
    s20p = np.r_[np.nan, s20[:-1]]
    slope = ok & (s20p <= 0) & (s20 > 0) & (c > m200) & (m2c >= 0) & (rsi >= 50)
    return {SIGS[0]: first(near & (m5 > m40) & (m40 > m20)),
            SIGS[1]: first(near & (m5 > m20) & (m20 > m40)),
            SIGS[2]: first(imminent), SIGS[3]: gc, SIGS[4]: slope}


def sim(F: dict, sig: np.ndarray, cost: float) -> list[tuple[int, float, int]]:
    o, c, s20 = F["open"], F["close"], F["s20"]
    n = len(c)
    out = []
    i = 205
    while i < n - 1:
        if not sig[i]:
            i += 1
            continue
        ei, ep = i + 1, o[i + 1]
        j, was_pos = ei, bool(s20[ei] > 0)
        while j < n - 1:
            if s20[j] > 0:
                was_pos = True
            elif was_pos and s20[j] < 0:
                break
            if j - ei > 600:   # 너무 오래 보유하면 정리 (약 3~4달)
                break
            j += 1
        xp = o[j + 1] if j + 1 < n else c[-1]
        out.append((int(F["t"][ei]), xp / ep - 1 - 2 * cost, j + 1 - ei))
        i = j + 1
    return out


def analyze(group: dict[str, list[tuple[str, pd.DataFrame, float]]]) -> None:
    for gname, items in group.items():
        recs = {s: dict(fw={h: [] for h in H}, ex={h: [] for h in H}, tr=[], held=0, bars=0) for s in SIGS}
        t_mid = []
        for sym, df, cost in items:
            if len(df) < 400:
                continue
            F = feats(df)
            S = signals(F)
            o, c = F["open"], F["close"]
            n = len(c)
            t_mid.append(np.median(F["t"]))
            for h in H:
                bidx = np.arange(205, n - 1 - h)
                base = np.nanmean(c[bidx + 1 + h] / o[bidx + 1] - 1) if len(bidx) else np.nan
                for s, sig in S.items():
                    idx = np.where(sig[205:n - 1 - h])[0] + 205
                    f = c[idx + 1 + h] / o[idx + 1] - 1 - 2 * cost
                    recs[s]["fw"][h] += list(f)
                    recs[s]["ex"][h] += list(f - base)
            for s, sig in S.items():
                tr = sim(F, sig, cost)
                recs[s]["tr"] += tr
                recs[s]["held"] += sum(x[2] for x in tr)
                recs[s]["bars"] += n - 205
        split = float(np.median(t_mid)) if t_mid else 0
        print(f"\n[{gname}] 종목 {len(items)}개")
        print(f"  {'신호':22s} {'횟수':>6s} | " + " | ".join(f"{h}시간 뒤(평소대비)" for h in H) + " || 매매(기울기 꺾임 매도): 1회 평균 · 중앙 · 승률 · 앞/뒤 기간 · 보유시간")
        for s in SIGS:
            r = recs[s]
            n_sig = len(r["fw"][H[0]])
            parts = []
            for h in H:
                ex = r["ex"][h]
                parts.append(f"{np.mean(ex) * 100:+6.2f}%p" if ex else "   -   ")
            tr = r["tr"]
            if tr:
                rr = np.array([x[1] for x in tr])
                a = [x[1] for x in tr if x[0] < split]
                b = [x[1] for x in tr if x[0] >= split]
                se = rr.std(ddof=1) / np.sqrt(len(rr)) if len(rr) > 1 else np.nan
                trade = (f"{len(rr):4d}회 {rr.mean() * 100:+.2f}% (t={rr.mean() / se:.1f}) · 중앙 {np.median(rr) * 100:+.2f}% · 승률 {np.mean(rr > 0) * 100:.0f}% · "
                         f"앞 {np.mean(a) * 100 if a else 0:+.2f}%/뒤 {np.mean(b) * 100 if b else 0:+.2f}% · 보유 {r['held'] / max(r['bars'], 1) * 100:.0f}%")
            else:
                trade = "거래 없음"
            print(f"  {s:22s} {n_sig:6d} | " + " | ".join(f"{p:>14s}" for p in parts) + " || " + trade)


def main() -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    uni = json.load(open(ROOT / "universe.json", encoding="utf-8"))["assets"]
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=8) as ex:
        dfs = dict(zip([a["symbol"] for a in uni], ex.map(fetch, [a["symbol"] for a in uni])))
    ok = {s: d for s, d in dfs.items() if d is not None and len(d) > 400}
    print(f"주식 1시간봉 받기: {len(ok)}/{len(uni)}종목 ({time.time() - t0:.0f}초)")
    group: dict[str, list] = {}
    for a in uni:
        d = ok.get(a["symbol"])
        if d is not None:
            group.setdefault(a["market"], []).append((a["symbol"], d, COST[a["market"]]))
    fut = []
    store = ROOT / "research_out" / "fstore"
    store.mkdir(parents=True, exist_ok=True)
    for spec in FUTURES:
        raw = yahoo_history(spec["symbol"], "730d", "60m").iloc[:-1]
        raw, _ = apply_rolls(raw, detect_rolls(spec, raw, store, []))
        px = float(raw["close"].iloc[-1])
        cost = (spec["tick_value"] + spec["comm_std"] / 2) / (px * spec["tick_value"] / spec["tick"])
        fut.append((spec["code"], raw, cost))
    group["선물"] = fut
    analyze(group)


if __name__ == "__main__":
    main()
