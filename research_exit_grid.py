"""매도 두 선(A, B) 숫자 찾기 — 매수는 고정: 준비 '주가>5선>40선>20선'(최근 50봉 안) + 20선↗40선 골든크로스.

매도: A선 < B선 이면 '종가 A선 이탈', A선 ≥ B선(골든크로스 이후)이면 '종가 B선 이탈' → 다음 봉 시가
A ∈ {10,20,30,40,50,60,80}, B ∈ {60,80,100,120,150,200,250}, A<B
1시간봉(약 2년 4개월) · 5분봉(약 2.5개월), 손절 없음 / 1.5 ATR, 비용 반영
견고성: 앞 기간으로 고르고 뒤 기간 확인 + 주변 숫자 평균(이웃 평균)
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
AS = [10, 20, 30, 40, 50, 60, 80]
BS = [60, 80, 100, 120, 150, 200, 250]


def add_mas(F: dict, close: np.ndarray) -> None:
    s = pd.Series(close)
    for w in sorted(set(AS + BS)):
        F[f"x{w}"] = s.rolling(w, min_periods=w).mean().to_numpy()


def simulate(F: dict, spec: dict, sig: np.ndarray, use_stop: bool, a: int, b: int) -> list[dict]:
    o, l, c, atr = F["open"], F["low"], F["close"], F["atr"]
    ma_a, ma_b = F[f"x{a}"], F[f"x{b}"]
    tick, tv, mtv, comm, mcomm = spec["tick"], spec["tick_value"], spec["micro_tick_value"], spec["comm_std"], spec["comm_micro"]
    n = len(c)
    out = []
    i = 260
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
                line = ma_a[j] if ma_a[j] < ma_b[j] else ma_b[j]
                if c[j] < line:
                    xp = o[j + 1]; j += 1; break
            j += 1
        if xp is None:
            xp, j = c[-1], n - 1
        ticks = (xp - ep) / tick - 2 - (1 if sh else 0)
        out.append(dict(t=int(F["t"][ei]), r=(ticks * tv - comm) / (risk / tick * tv), usd=ticks * mtv - mcomm, bars=j - ei, stopped=sh))
        i = j
    return out


def run(tf: str) -> pd.DataFrame:
    store = ROOT / "research_out" / "fstore"
    store.mkdir(parents=True, exist_ok=True)
    data = {}
    for spec in FUTURES:
        raw = R.load_5m(spec) if tf == "5분봉" else yahoo_history(spec["symbol"], "730d", "60m").iloc[:-1]
        adj, _ = apply_rolls(raw, detect_rolls(spec, yahoo_history(spec["symbol"], "730d", "60m"), store, []))
        F = R.feats(adj)
        add_mas(F, F["close"])
        data[spec["code"]] = dict(spec=spec, F=F, sig=R.entry_sig(F, R.ENTRIES[0]))
    split = int(np.median(np.concatenate([d["F"]["t"] for d in data.values()])))
    k = lambda t: datetime.fromtimestamp(t, KST).strftime("%Y-%m-%d")  # noqa: E731
    print(f"\n################ {tf} (앞/뒤 나눔 {k(split)}) ################")
    rows = []
    for st, a, b in itertools.product(R.STOPS, AS, BS):
        if a >= b:
            continue
        allt, pa, pb, per = [], [], [], {}
        for code, d in data.items():
            tr = simulate(d["F"], d["spec"], d["sig"], st != "손절 없음", a, b)
            per[code] = R.summ(tr)["r"]
            allt += tr; pa += [x for x in tr if x["t"] < split]; pb += [x for x in tr if x["t"] >= split]
        s, sa, sb = R.summ(allt), R.summ(pa), R.summ(pb)
        rows.append(dict(손절=st, A=a, B=b, 거래=s["n"], 승률=s["win"], R=s["r"], t=s["t"], 달러=s["usd"], 최대손실=s["dd"],
                         앞R=sa["r"], 뒤R=sb["r"], 앞승률=sa["win"], 뒤승률=sb["win"], NQ=per["NQ"], GC=per["GC"], CL=per["CL"],
                         보유봉=np.median([x["bars"] for x in allt]) if allt else np.nan))
    D = pd.DataFrame(rows)
    # 이웃 평균: A·B 한 칸씩 옆 숫자들의 '앞 기간 R' 평균 (튀는 값 걸러내기)
    def neigh(r):
        ia, ib = AS.index(r.A), BS.index(r.B)
        nb = D[(D.손절 == r.손절) & D.A.isin(AS[max(0, ia - 1):ia + 2]) & D.B.isin(BS[max(0, ib - 1):ib + 2])]
        return nb["앞R"].mean()
    D["앞R_이웃평균"] = D.apply(neigh, axis=1)
    D.to_csv(ROOT / "research_out" / f"exit_grid_{tf}.csv", index=False)
    for st in R.STOPS:
        g = D[D.손절 == st]
        print(f"\n  [{st}] 1회 R 표 (전체 기간, 행=A 짧은 선, 열=B 긴 선)")
        print(g.pivot(index="A", columns="B", values="R").round(2).to_string())
        print(f"  [{st}] 뒤 기간 1회 R 표")
        print(g.pivot(index="A", columns="B", values="뒤R").round(2).to_string())
        pick = g.sort_values("앞R_이웃평균", ascending=False).iloc[0]
        cur = g[(g.A == 40) & (g.B == 120)].iloc[0]
        print(f"  ▶ 앞 기간(이웃 평균)으로 고른 숫자: A={int(pick.A)}, B={int(pick.B)} → 앞 {pick.앞R:+.2f}R(승률 {pick.앞승률:.0f}%) / 뒤 {pick.뒤R:+.2f}R(승률 {pick.뒤승률:.0f}%) · 전체 {int(pick.거래)}회 {pick.R:+.2f}R ${pick.달러:,.0f} 최대손실 ${pick.최대손실:,.0f}")
        print(f"    지난번 40/120 : 앞 {cur.앞R:+.2f}R / 뒤 {cur.뒤R:+.2f}R · 전체 {int(cur.거래)}회 {cur.R:+.2f}R ${cur.달러:,.0f}")
        print(f"    뒤 기간 이익 조합 비율 {(g.뒤R > 0).mean() * 100:.0f}% · 앞-뒤 순위 상관 {g[['앞R', '뒤R']].corr(method='spearman').iloc[0, 1]:+.2f}")
    return D


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    run("1시간봉")
    run("5분봉")
