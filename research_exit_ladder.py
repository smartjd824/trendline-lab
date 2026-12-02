"""매도선 사다리(여러 단계): 추세가 확인될수록 매도 기준을 더 긴 선으로 옮김 — 선물 1시간봉.

매수(고정): 준비 '주가>5선>40선>20선'(최근 50봉 안) + 20선↗40선 골든크로스, 다음 봉 시가
매도: 선 [L1<L2<...<Lk]. 기준선 = L1에서 시작해 'L(i) 선 ≥ L(i+1) 선'이 이어지는 가장 긴 선.
      종가 < 기준선 → 다음 봉 시가 매도.
      '계단식 고정' 변형: 한 번 올라간 단계는 내려오지 않음.
손절: 없음 / 넓은 비상 손절 4 ATR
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
LADDERS = [(50,), (100,), (200,),
           (40, 120), (50, 200),
           (20, 50, 200), (30, 60, 200), (20, 60, 150), (50, 100, 200), (30, 100, 250), (40, 120, 250),
           (20, 40, 100, 200), (20, 50, 120, 250), (30, 60, 120, 250), (10, 30, 100, 250),
           (20, 40, 80, 150, 250), (10, 30, 60, 120, 250)]
STOPS = {"손절 없음": None, "비상 손절 4ATR": 4.0}
MODES = ["오르내림", "계단식 고정"]


def simulate(F: dict, spec: dict, sig: np.ndarray, ladder: tuple, stop_mult: float | None, ratchet: bool) -> list[dict]:
    o, l, c, atr = F["open"], F["low"], F["close"], F["atr"]
    lines = [F[f"L{w}"] for w in ladder]
    tick, tv, mtv, comm, mcomm = spec["tick"], spec["tick_value"], spec["micro_tick_value"], spec["comm_std"], spec["comm_micro"]
    n = len(c)
    out = []
    i = 260
    while i < n - 1:
        if not sig[i]:
            i += 1
            continue
        ei, ep = i + 1, o[i + 1]
        a = atr[i] if np.isfinite(atr[i]) else ep * 0.002
        risk = max(a * 1.5, tick * 4)                       # R 계산 기준은 1.5 ATR로 통일
        stop = ep - a * stop_mult if stop_mult else -np.inf
        stage_max = 0
        j, xp, sh, stages = ei, None, False, []
        while j < n:
            if stop_mult:
                if j > ei and o[j] <= stop:
                    xp, sh = o[j], True; break
                if l[j] <= stop:
                    xp, sh = stop, True; break
            if j + 1 < n:
                st = 0
                while st + 1 < len(lines) and lines[st][j] >= lines[st + 1][j]:
                    st += 1
                if ratchet:
                    stage_max = max(stage_max, st)
                    st = stage_max
                stages.append(st)
                if c[j] < lines[st][j]:
                    xp = o[j + 1]; j += 1; break
            j += 1
        if xp is None:
            xp, j = c[-1], n - 1
        ticks = (xp - ep) / tick - 2 - (1 if sh else 0)
        out.append(dict(t=int(F["t"][ei]), r=(ticks * tv - comm) / (risk / tick * tv), usd=ticks * mtv - mcomm,
                        bars=j - ei, stopped=sh, top=max(stages) if stages else 0))
        i = j
    return out


def main() -> None:
    pd.set_option("display.width", 260); pd.set_option("display.max_rows", 200)
    store = ROOT / "research_out" / "fstore"
    store.mkdir(parents=True, exist_ok=True)
    data = {}
    widths = sorted({w for lad in LADDERS for w in lad})
    for spec in FUTURES:
        raw = yahoo_history(spec["symbol"], "730d", "60m").iloc[:-1]
        adj, _ = apply_rolls(raw, detect_rolls(spec, raw, store, []))
        F = R.feats(adj)
        s = pd.Series(F["close"])
        for w in widths:
            F[f"L{w}"] = s.rolling(w, min_periods=w).mean().to_numpy()
        data[spec["code"]] = dict(spec=spec, F=F, sig=R.entry_sig(F, R.ENTRIES[0]))
    split = int(np.median(np.concatenate([d["F"]["t"] for d in data.values()])))
    print("1시간봉 · 앞/뒤 나눔", datetime.fromtimestamp(split, KST).strftime("%Y-%m-%d"))
    rows = []
    for lad, (sn, sm), mode in itertools.product(LADDERS, STOPS.items(), MODES):
        if len(lad) == 1 and mode == "계단식 고정":
            continue
        allt, pa, pb, per = [], [], [], {}
        for code, d in data.items():
            tr = simulate(d["F"], d["spec"], d["sig"], lad, sm, mode == "계단식 고정")
            per[code] = R.summ(tr)["r"]
            allt += tr; pa += [x for x in tr if x["t"] < split]; pb += [x for x in tr if x["t"] >= split]
        s, sa, sb = R.summ(allt), R.summ(pa), R.summ(pb)
        rows.append(dict(단계=len(lad), 선="-".join(map(str, lad)), 손절=sn, 방식=mode if len(lad) > 1 else "-",
                         거래=s["n"], 승률=s["win"], R=s["r"], t=s["t"], 달러=s["usd"], 최대손실=s["dd"],
                         앞R=sa["r"], 뒤R=sb["r"], 뒤승률=sb["win"], 보유시간=np.median([x["bars"] for x in allt]),
                         NQ=per["NQ"], GC=per["GC"], CL=per["CL"], 손절비율=np.mean([x["stopped"] for x in allt]) * 100))
    D = pd.DataFrame(rows)
    D.to_csv(ROOT / "research_out" / "exit_ladder_1h.csv", index=False)
    cols = ["단계", "선", "방식", "거래", "승률", "R", "t", "달러", "최대손실", "앞R", "뒤R", "뒤승률", "보유시간", "NQ", "GC", "CL"]
    for sn in STOPS:
        print(f"\n===== {sn} =====")
        g = D[D.손절 == sn].sort_values(["단계", "R"], ascending=[True, False])
        print(g[cols + (["손절비율"] if sn != "손절 없음" else [])].round(2).to_string(index=False))
        print("\n  단계 수별 평균:")
        print(g.groupby("단계")[["R", "앞R", "뒤R", "승률", "뒤승률", "최대손실", "보유시간"]].mean().round(2).to_string())
        print("  방식별 평균 (2단 이상):")
        print(g[g.단계 > 1].groupby("방식")[["R", "앞R", "뒤R", "승률", "최대손실"]].mean().round(2).to_string())


if __name__ == "__main__":
    main()
