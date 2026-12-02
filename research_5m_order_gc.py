"""선물 5분봉: '주가>5선>40선>20선' 준비 → 20선이 40선 상향 돌파 때 매수 → 종가 120선 이탈 때 매도 (200선 조건 없음).

자료: 야후 5분봉 60일 + futures-data 브랜치에 쌓아 둔 5분봉, 월물 교체 보정
체결: 신호 봉 종가 판단 → 다음 봉 시가, 비용 = 미끄러짐 1틱씩(+손절 1틱) + 수수료
손절: 없음 / 처음 손절 1.5 ATR 두 가지
"""

from __future__ import annotations

import io
import itertools
import sys
import time
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from futures_engine.engine import FUTURES, apply_rolls, detect_rolls, yahoo_history  # noqa: E402

RAW = "https://raw.githubusercontent.com/smartjd824/trendline-lab/futures-data/futures/store/continuous"
KST = timezone(timedelta(hours=9))
ENTRIES = ["① 준비(50봉 안)+골든크로스", "② 준비(20봉 안)+골든크로스", "③ 골든크로스만", "④ 골든크로스+주가>5선"]
STOPS = ["손절 없음", "손절 1.5ATR"]
SESS = ["하루 종일", "미국 정규장"]


def load_5m(spec: dict) -> pd.DataFrame:
    sym = spec["symbol"]
    parts = [yahoo_history(sym, "60d", "5m")]
    try:
        raw = urllib.request.urlopen(f"{RAW}/{sym.replace('=', '_')}_5m.csv.gz", timeout=30).read()
        parts.append(pd.read_csv(io.BytesIO(raw), compression="gzip"))
    except Exception:
        pass
    df = pd.concat(parts).drop_duplicates("ts_utc", keep="last").sort_values("ts_utc").reset_index(drop=True)
    return df[(df["open"] > 0) & (df["close"] > 0)].iloc[:-1].reset_index(drop=True)


def feats(df: pd.DataFrame) -> dict:
    c = df["close"].astype(float)
    F = {k: df[k].to_numpy(float) for k in ("open", "high", "low", "close")}
    for w in (5, 20, 40, 120):
        F[f"ma{w}"] = c.rolling(w, min_periods=w).mean().to_numpy()
    pc = c.shift(1)
    tr = pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()], axis=1).max(axis=1)
    F["atr"] = tr.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean().to_numpy()
    F["t"] = df["ts_utc"].to_numpy(np.int64)
    et = pd.to_datetime(F["t"], unit="s", utc=True).tz_convert("America/New_York")
    mins = np.asarray(et.hour) * 60 + np.asarray(et.minute)
    F["rth"] = (mins >= 570) & (mins < 960)
    return F


def entry_sig(F: dict, name: str) -> np.ndarray:
    c, m5, m20, m40 = F["close"], F["ma5"], F["ma20"], F["ma40"]
    ok = np.isfinite(m40) & np.isfinite(F["ma120"])
    gc = ok & (np.r_[np.nan, m20[:-1]] <= np.r_[np.nan, m40[:-1]]) & (m20 > m40)
    setup = ok & (c > m5) & (m5 > m40) & (m40 > m20)
    recent = lambda k: pd.Series(setup).rolling(k, min_periods=1).max().shift(1).fillna(0).to_numpy().astype(bool)  # noqa: E731
    if name == ENTRIES[0]:
        return gc & recent(50)
    if name == ENTRIES[1]:
        return gc & recent(20)
    if name == ENTRIES[2]:
        return gc
    return gc & (c > m5)


def simulate(F: dict, spec: dict, sig: np.ndarray, use_stop: bool) -> list[dict]:
    o, l, c, atr, m120 = F["open"], F["low"], F["close"], F["atr"], F["ma120"]
    tick, tv, mtv, comm, mcomm = spec["tick"], spec["tick_value"], spec["micro_tick_value"], spec["comm_std"], spec["comm_micro"]
    n = len(c)
    out = []
    i = 130
    while i < n - 1:
        if not sig[i]:
            i += 1
            continue
        ei, ep = i + 1, o[i + 1]
        risk = max((atr[i] if np.isfinite(atr[i]) else ep * 0.002) * 1.5, tick * 4)
        stop = ep - risk
        j, xp, sh = ei, None, False
        while j < n:
            if use_stop:
                if j > ei and o[j] <= stop:
                    xp, sh = o[j], True; break
                if l[j] <= stop:
                    xp, sh = stop, True; break
            if j + 1 < n and c[j] < m120[j]:
                xp = o[j + 1]; j += 1; break
            j += 1
        if xp is None:
            xp, j = c[-1], n - 1
        ticks = (xp - ep) / tick - 2 - (1 if sh else 0)
        out.append(dict(t=int(F["t"][ei]), r=(ticks * tv - comm) / (risk / tick * tv), usd=ticks * mtv - mcomm, bars=j - ei,
                        ret=(xp - ep) / ep * 100, stopped=sh))
        i = j
    return out


def summ(tr: list[dict]) -> dict:
    if not tr:
        return dict(n=0, win=np.nan, r=np.nan, usd=0.0, dd=0.0, hold=np.nan, t=np.nan, stop=np.nan)
    r = np.array([x["r"] for x in tr]); u = np.array([x["usd"] for x in tr]); cum = np.cumsum(u)
    se = r.std(ddof=1) / np.sqrt(len(r)) if len(r) > 1 else np.nan
    return dict(n=len(r), win=float(np.mean(u > 0) * 100), r=float(r.mean()), usd=float(u.sum()),
                dd=float(np.max(np.maximum.accumulate(np.r_[0, cum]) - np.r_[0, cum])),
                hold=float(np.median([x["bars"] for x in tr]) * 5), t=float(r.mean() / se) if se else np.nan,
                stop=float(np.mean([x["stopped"] for x in tr]) * 100))


def main() -> None:
    pd.set_option("display.width", 260)
    store = ROOT / "research_out" / "fstore"
    store.mkdir(parents=True, exist_ok=True)
    data = {}
    for spec in FUTURES:
        raw = load_5m(spec)
        adj, applied = apply_rolls(raw, detect_rolls(spec, yahoo_history(spec["symbol"], "730d", "60m"), store, []))
        F = feats(adj)
        k = lambda t: datetime.fromtimestamp(t, KST).strftime("%m-%d")  # noqa: E731
        bh = (adj.close.iloc[-1] / adj.open.iloc[130] - 1) * 100
        print(f"{spec['name']}: 5분봉 {len(adj):,}개 ({k(adj.ts_utc.iloc[0])} ~ {k(adj.ts_utc.iloc[-1])}) · 월물 보정 {len(applied)}건 · 그냥 들고 있기 {bh:+.1f}%")
        data[spec["code"]] = dict(spec=spec, F=F)
    split = int(np.median(np.concatenate([d["F"]["t"] for d in data.values()])))
    print("앞/뒤 나누는 시점:", datetime.fromtimestamp(split, KST).strftime("%m-%d %H:%M"))
    rows = []
    for en, st, se in itertools.product(ENTRIES, STOPS, SESS):
        rec = dict(매수=en, 손절=st, 시간=se)
        pa, pb, allt = [], [], []
        for code, d in data.items():
            sig = entry_sig(d["F"], en)
            if se == "미국 정규장":
                sig = sig & d["F"]["rth"]
            tr = simulate(d["F"], d["spec"], sig, st != "손절 없음")
            s = summ(tr)
            rec[f"{code}"] = f"{s['n']}회 {s['win']:.0f}% {s['r']:+.2f}R ${s['usd']:,.0f}" if s["n"] else "-"
            allt += tr
            pa += [x for x in tr if x["t"] < split]; pb += [x for x in tr if x["t"] >= split]
        s, a, b = summ(allt), summ(pa), summ(pb)
        rec.update({"거래": s["n"], "승률": s["win"], "1회R": s["r"], "t값": s["t"], "마이크로$": s["usd"], "최대손실$": s["dd"],
                    "보유(분,중앙)": s["hold"], "손절비율%": s["stop"], "앞R": a["r"], "뒤R": b["r"], "앞승률": a["win"], "뒤승률": b["win"]})
        rows.append(rec)
    R = pd.DataFrame(rows)
    R.to_csv(ROOT / "research_out" / "futures_5m_order_gc.csv", index=False)
    print(R[["매수", "손절", "시간", "거래", "승률", "1회R", "t값", "마이크로$", "최대손실$", "보유(분,중앙)", "손절비율%", "앞R", "뒤R", "앞승률", "뒤승률"]].round(2).to_string(index=False))
    print("\n종목별 (거래 · 승률 · 1회R · 마이크로$):")
    print(R[["매수", "손절", "시간", "NQ", "GC", "CL"]].to_string(index=False))


if __name__ == "__main__":
    main()
