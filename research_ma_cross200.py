"""이평선 정렬(5>40>20) + 200일선 상향 돌파 매수 — 주식 전 종목 · 선물 종합 검증.

신호 (모두 그날 종가로 판단 → 다음 날(다음 봉) 시가 매수, 미래 정보 없음)
  A  : 5일선 > 40일선 > 20일선 상태에서 종가가 200일선 상향 돌파   ← 사용자 아이디어
  B  : 5일선 > 20일선 > 40일선 상태에서 200일선 상향 돌파           ← 비교 (정배열)
  0  : 200일선 상향 돌파만                                          ← 비교 (조건 없음)
효과 측정
  1) 사건 연구: 매수 뒤 5·20·60봉 수익률(비용 뺌) − 같은 종목 '아무 날' 평균 수익률
  2) 매매 시험: 매도 = 200선 아래 마감 / 20선 기울기 꺾임 / 5선<20선 / 20봉 보유 (손절 없음), 한 번에 1포지션
     → 종목별 누적 수익률을 같은 기간 단순보유와 비교
비용(한쪽): 한국 0.25%, 미국 0.10%, 코인 0.15%, 선물 = 1틱 미끄러짐 + 수수료 절반
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

COST = {"KOSPI": 0.0025, "KOSDAQ": 0.0025, "US": 0.0010, "CRYPTO": 0.0015}
H = (5, 20, 60)
EXITS = ("200선 아래", "기울기 꺾임", "5선<20선", "20봉 보유")
SIGS = ("A: 5>40>20 + 200돌파", "B: 5>20>40 + 200돌파", "0: 200돌파만")


def feats(df: pd.DataFrame) -> dict:
    c = df["close"].astype(float)
    F = {k: df[k].to_numpy(float) for k in ("open", "high", "low", "close")}
    for w in (5, 20, 40, 200):
        F[f"ma{w}"] = c.rolling(w, min_periods=w).mean().to_numpy()
    pc = c.shift(1)
    tr = pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean().to_numpy()
    ma20 = F["ma20"]
    F["s20"] = (ma20 - np.r_[np.full(3, np.nan), ma20[:-3]]) / atr
    return F


def signals(F: dict) -> dict[str, np.ndarray]:
    c, m5, m20, m40, m200 = F["close"], F["ma5"], F["ma20"], F["ma40"], F["ma200"]
    pc, pm200 = np.r_[np.nan, c[:-1]], np.r_[np.nan, m200[:-1]]
    ok = np.isfinite(m200) & np.isfinite(pm200) & np.isfinite(m40)
    cross = ok & (pc <= pm200) & (c > m200)
    return {SIGS[0]: cross & (m5 > m40) & (m40 > m20),
            SIGS[1]: cross & (m5 > m20) & (m20 > m40),
            SIGS[2]: cross}


def event_study(F: dict, sig: np.ndarray, cost: float) -> dict:
    o, c = F["open"], F["close"]
    n = len(c)
    out = {}
    for h in H:
        idx = np.where(sig[:n - 1 - h])[0]
        base_idx = np.arange(200, n - 1 - h)
        f = c[idx + 1 + h] / o[idx + 1] - 1 - 2 * cost
        b = c[base_idx + 1 + h] / o[base_idx + 1] - 1 - 2 * cost
        out[h] = (f, float(np.nanmean(b)) if len(b) else np.nan)
    return out


def trade_sim(F: dict, sig: np.ndarray, exit_: str, cost: float) -> tuple[list[float], int]:
    o, c, m20, m5, m200, s20 = F["open"], F["close"], F["ma20"], F["ma5"], F["ma200"], F["s20"]
    n = len(c)
    rets, held = [], 0
    i = 200
    while i < n - 1:
        if not sig[i]:
            i += 1
            continue
        ei, ep = i + 1, o[i + 1]
        j = ei
        was_pos = s20[ei] > 0 if np.isfinite(s20[ei]) else False
        while j < n - 1:
            if exit_ == "200선 아래" and c[j] < m200[j]:
                break
            if exit_ == "기울기 꺾임":
                if s20[j] > 0:
                    was_pos = True
                elif was_pos and s20[j] < 0:   # 상승하던 20선이 꺾일 때
                    break
            if exit_ == "5선<20선" and m5[j] < m20[j]:
                break
            if exit_ == "20봉 보유" and j - ei + 1 >= 20:
                break
            j += 1
        xp = o[j + 1] if j + 1 < n else c[-1]
        rets.append(xp / ep - 1 - 2 * cost)
        held += j + 1 - ei
        i = j + 1
    return rets, held


def run_universe(frames: dict[str, tuple[str, pd.DataFrame, float]]) -> pd.DataFrame:
    rows = []
    for sym, (mkt, df, cost) in frames.items():
        if len(df) < 320:
            continue
        F = feats(df)
        S = signals(F)
        n = len(F["close"])
        bh = F["close"][-1] / F["open"][201] - 1
        for sname, sig in S.items():
            es = event_study(F, sig, cost)
            rec = dict(sym=sym, mkt=mkt, sig=sname, n_sig=int(sig[200:n - 1].sum()), bh=bh)
            for h in H:
                f, b = es[h]
                rec[f"f{h}"] = list(f)
                rec[f"b{h}"] = b
            for ex in EXITS:
                r, held = trade_sim(F, sig, ex, cost)
                rec[f"{ex}|ret"] = float(np.prod([1 + x for x in r]) - 1) if r else 0.0
                rec[f"{ex}|n"] = len(r)
                rec[f"{ex}|win"] = float(np.mean([x > 0 for x in r])) if r else np.nan
                rec[f"{ex}|avg"] = float(np.mean(r)) if r else np.nan
                rec[f"{ex}|time"] = held / (n - 201)
            rows.append(rec)
    return pd.DataFrame(rows)


def report(res: pd.DataFrame, title: str) -> None:
    print(f"\n{'=' * 18} {title} {'=' * 18}")
    for mkt, g in res.groupby("mkt"):
        print(f"\n[{mkt}] 종목 {g['sym'].nunique()}개")
        for sname in SIGS:
            s = g[g["sig"] == sname]
            n_sig = int(s["n_sig"].sum())
            line = f"  {sname:22s} 신호 {n_sig:4d}번 |"
            for h in H:
                vals = [x for lst in s[f"f{h}"] for x in lst]
                if not vals:
                    line += f" {h}봉 -       |"
                    continue
                # 같은 종목 평소 대비 초과 수익 (종목별 신호 수로 가중)
                ex = np.mean([x - b for lst, b in zip(s[f"f{h}"], s[f"b{h}"]) for x in lst])
                line += f" {h}봉 {np.mean(vals) * 100:+5.1f}% (평소대비 {ex * 100:+5.1f}%p, 상승 {np.mean(np.array(vals) > 0) * 100:3.0f}%) |"
            print(line)
        print("  ── 매매 시험 (종목별 누적수익 vs 같은 기간 단순보유, 중앙값) ──")
        print(f"  {'':22s} 단순보유 중앙 {g[g['sig'] == SIGS[0]]['bh'].median() * 100:+.0f}%")
        for sname in SIGS:
            s = g[g["sig"] == sname]
            parts = []
            for ex in EXITS:
                act = s[s[f"{ex}|n"] > 0]
                if act.empty:
                    parts.append(f"{ex}: 거래없음")
                    continue
                beat = (act[f"{ex}|ret"] > act["bh"]).mean() * 100
                tr = act[f"{ex}|n"].sum()
                avg = np.nansum(act[f"{ex}|avg"] * act[f"{ex}|n"]) / tr
                parts.append(f"{ex}: 1회 {avg * 100:+.1f}% · 누적중앙 {act[f'{ex}|ret'].median() * 100:+.0f}% · 보유를이긴종목 {beat:.0f}% · 보유기간 {act[f'{ex}|time'].median() * 100:.0f}%")
            print(f"  {sname:22s} " + "\n  " + " " * 23 + ("\n  " + " " * 23).join(parts))


def stocks() -> pd.DataFrame:
    from backend.data_loader import load_all_cached_ohlcv
    data = load_all_cached_ohlcv()
    uni = json.load(open(ROOT / "universe.json", encoding="utf-8"))["assets"]
    frames = {}
    for a in uni:
        df = data.get(a["symbol"])
        if df is None:
            continue
        df = df[(df["open"] > 0) & (df["close"] > 0)].reset_index(drop=True)
        frames[a["symbol"]] = (a["market"], df, COST[a["market"]])
    return run_universe(frames)


def futures() -> pd.DataFrame:
    from futures_engine.engine import FUTURES, apply_rolls, detect_rolls, yahoo_history
    store = ROOT / "research_out" / "fstore"
    store.mkdir(parents=True, exist_ok=True)
    frames = {}
    for spec in FUTURES:
        for tf, per, iv in (("1시간봉", "730d", "60m"), ("일봉", "10y", "1d")):
            raw = yahoo_history(spec["symbol"], per, iv)
            if iv == "60m":
                raw, _ = apply_rolls(raw, detect_rolls(spec, raw, store, []))
            else:
                raw = raw[raw["ts_utc"] >= int(pd.Timestamp("2017-06-01", tz="UTC").timestamp())].reset_index(drop=True)
            px = float(raw["close"].iloc[-1])
            notional = px * spec["tick_value"] / spec["tick"]
            cost = (spec["tick_value"] + spec["comm_std"] / 2) / notional   # 한쪽 비용 비율
            frames[f"{spec['code']} {tf}"] = (f"선물 {tf}", raw, cost)
    return run_universe(frames)


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    out = ROOT / "research_out"
    out.mkdir(exist_ok=True)
    rs = stocks()
    report(rs, "주식 (일봉, 2019-04 ~ 2026-11)")
    rf = futures()
    report(rf, "선물 (1시간봉 2년4개월 · 일봉 8년8개월)")
    pd.concat([rs, rf]).drop(columns=[f"f{h}" for h in H]).to_csv(out / "ma_cross200.csv", index=False)
