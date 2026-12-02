"""매도 규칙 바꾸기: 40선<120선이면 '종가 40선 이탈' 매도, 40선>120선(골든크로스 이후)이면 '종가 120선 이탈' 매도.

매수는 research_5m_order_gc.py 와 같음 (준비 '주가>5>40>20' + 20선↗40선 골든크로스 등, 200선 조건 없음)
5분봉(약 2.5개월) + 1시간봉(약 2년 4개월) 모두. 비용 반영, 손절 없음 / 1.5 ATR.
"""

from __future__ import annotations

import itertools
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import research_5m_order_gc as R  # noqa: E402
from futures_engine.engine import FUTURES, apply_rolls, detect_rolls, yahoo_history  # noqa: E402

KST = timezone(timedelta(hours=9))
EXITS = ["120선 이탈 (지난번)", "40선/120선 바꾸기 (새 규칙)"]


def simulate(F: dict, spec: dict, sig: np.ndarray, use_stop: bool, exit_: str) -> list[dict]:
    o, l, c, atr, m40, m120 = F["open"], F["low"], F["close"], F["atr"], F["ma40"], F["ma120"]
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
            if j + 1 < n:
                if exit_.startswith("120"):
                    out_sig = c[j] < m120[j]
                else:
                    out_sig = (c[j] < m40[j]) if m40[j] < m120[j] else (c[j] < m120[j])
                if out_sig:
                    xp = o[j + 1]; j += 1; break
            j += 1
        if xp is None:
            xp, j = c[-1], n - 1
        ticks = (xp - ep) / tick - 2 - (1 if sh else 0)
        out.append(dict(t=int(F["t"][ei]), r=(ticks * tv - comm) / (risk / tick * tv), usd=ticks * mtv - mcomm, bars=j - ei, stopped=sh))
        i = j
    return out


def run(tf: str) -> None:
    store = ROOT / "research_out" / "fstore"
    store.mkdir(parents=True, exist_ok=True)
    data = {}
    for spec in FUTURES:
        if tf == "5분봉":
            raw = R.load_5m(spec)
        else:
            raw = yahoo_history(spec["symbol"], "730d", "60m").iloc[:-1]
        adj, _ = apply_rolls(raw, detect_rolls(spec, yahoo_history(spec["symbol"], "730d", "60m"), store, []))
        data[spec["code"]] = dict(spec=spec, F=R.feats(adj))
    minutes = 5 if tf == "5분봉" else 60
    split = int(np.median(np.concatenate([d["F"]["t"] for d in data.values()])))
    first = min(d["F"]["t"][0] for d in data.values())
    last = max(d["F"]["t"][-1] for d in data.values())
    k = lambda t: datetime.fromtimestamp(t, KST).strftime("%Y-%m-%d")  # noqa: E731
    print(f"\n################ {tf} ({k(first)} ~ {k(last)}, 앞/뒤 나눔 {k(split)}) ################")
    rows = []
    for en, ex, st, se in itertools.product(R.ENTRIES, EXITS, R.STOPS, R.SESS):
        rec = dict(매수=en, 매도=ex, 손절=st, 시간=se)
        allt, pa, pb = [], [], []
        for code, d in data.items():
            sig = R.entry_sig(d["F"], en)
            if se == "미국 정규장":
                sig = sig & d["F"]["rth"]
            tr = simulate(d["F"], d["spec"], sig, st != "손절 없음", ex)
            s = R.summ(tr)
            rec[code] = f"{s['n']}회 {s['win']:.0f}% {s['r']:+.2f}R ${s['usd']:,.0f}" if s["n"] else "-"
            allt += tr; pa += [x for x in tr if x["t"] < split]; pb += [x for x in tr if x["t"] >= split]
        s, a, b = R.summ(allt), R.summ(pa), R.summ(pb)
        rec.update({"거래": s["n"], "승률": s["win"], "1회R": s["r"], "t값": s["t"], "마이크로$": s["usd"], "최대손실$": s["dd"],
                    "보유(분,중앙)": s["hold"] / 5 * minutes if s["n"] else np.nan, "앞R": a["r"], "뒤R": b["r"]})
        rows.append(rec)
    D = pd.DataFrame(rows)
    D.to_csv(ROOT / "research_out" / f"dyn_exit_{tf}.csv", index=False)
    cols = ["매수", "매도", "손절", "시간", "거래", "승률", "1회R", "t값", "마이크로$", "최대손실$", "보유(분,중앙)", "앞R", "뒤R"]
    print(D[D.매수 == R.ENTRIES[0]][cols].round(2).to_string(index=False))
    print("\n  매도 방식별 평균 (매수·손절·시간 모든 조합 평균):")
    print(D.groupby("매도")[["승률", "1회R", "앞R", "뒤R", "마이크로$"]].mean().round(2).to_string())
    best = D.sort_values("1회R", ascending=False).head(5)
    print("\n  1회 R 상위 5개:")
    print(best[cols + ["NQ", "GC", "CL"]].round(2).to_string(index=False))


if __name__ == "__main__":
    pd.set_option("display.width", 280)
    run("5분봉")
    run("1시간봉")
