"""3년 전·4년 전 포함 해마다 다시 — 일봉 (1시간봉은 2024-07 이전 자료가 없어 일봉으로), 롱·숏 모두.

기간(12-15 ~ 다음 해 12-14 한 해씩): 4년 전 2022 / 3년 전 2023 / 2년 전 2024 / 1년 전 2025 / 최근 2026 + 4년 전체
전략: research_short_grid의 진입 10 × 필터 4 × 청산 7, 롱(가격 뒤집어 적용)·숏 — 일봉 숫자(돌파 20·55일, 긴선 200일, 시간 청산 10일)
자료: 야후 연속월물 일봉 (월물 교체 보정 없음)
"""

from __future__ import annotations

import itertools
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import futures_engine.engine as E  # noqa: E402
from research_futures_short import mirror  # noqa: E402
from research_short_grid import EXITS, entries, features, filters, sim_short  # noqa: E402

TF = dict(brk=(20, 55), long=200, month=21, time=10, warm=250)
TS = lambda s: int(pd.Timestamp(s, tz="UTC").timestamp())  # noqa: E731
PERIODS = {"4년 전 (2022)": (TS("2021-12-15"), TS("2022-12-15")), "3년 전 (2023)": (TS("2022-12-15"), TS("2023-12-15")),
           "2년 전 (2024)": (TS("2023-12-15"), TS("2024-12-15")), "1년 전 (2025)": (TS("2024-12-15"), TS("2025-12-15")),
           "최근 (2026)": (TS("2025-12-15"), TS("2026-12-31")), "4~5년 전체": (TS("2021-12-15"), TS("2026-12-31"))}
CURRENT = [("롱", "SLP", "200선↓", "S20", "기울기형 롱"), ("롱", "DC_SET", "없음", "LAD", "사다리 롱"), ("롱", "DC_SET", "긴선↓", "LADF", "사다리 롱 + 긴 추세 필터 + 10-30-60"),
           ("롱", "LOSE120", "없음", "LAD", "120선 회복 롱"), ("숏", "DC", "200선↓", "S20", "데드크로스 숏 (금 숏 형태)"), ("숏", "X200", "200선↓", "S50", "200선 하향 돌파 숏 (크루드 숏)")]


def main() -> None:
    pd.set_option("display.width", 260); pd.set_option("display.max_rows", 300)
    rows = []
    for spec in E.FUTURES:
        d = E.yahoo_history(spec["symbol"], "max", "1d")
        d = d[d["ts_utc"] >= TS("2019-06-01")].iloc[:-1].reset_index(drop=True)
        c, t = d["close"].to_numpy(), d["ts_utc"].to_numpy()
        chg = {}
        for pn, (a, b) in PERIODS.items():
            i, j = np.searchsorted(t, a), min(np.searchsorted(t, b), len(t)) - 1
            chg[pn] = (c[j] / c[i] - 1) * 100
        print(spec["code"], " · ".join(f"{k} {v:+.1f}%" for k, v in chg.items()), flush=True)
        for side, dd in (("롱", mirror(d)), ("숏", d)):
            F = features(dd.reset_index(drop=True), TF)
            EN, FI = entries(F, TF), filters(F, TF)
            for (en, s), (fn, f), ex in itertools.product(EN.items(), FI.items(), EXITS):
                tr = sim_short(F, s & f, ex, spec, TF)
                tt = np.array([x["t"] for x in tr]); u = np.array([x["usd"] for x in tr]); r = np.array([x["r"] for x in tr])
                for pn, (a, b) in PERIODS.items():
                    m = (tt >= a) & (tt < b) if len(tt) else np.array([], bool)
                    rr = r[m] if len(r) else r
                    cum = np.cumsum(rr) if len(rr) else np.zeros(1)
                    rows.append(dict(종목=spec["code"], 방향=side, 진입=en, 필터=fn, 청산=ex, 기간=pn, 가격변화=chg[pn], 거래=int(m.sum()),
                                     R=rr.sum(), 달러=u[m].sum() if len(u) else 0.0,
                                     최대손실R=float(np.max(np.maximum.accumulate(np.r_[0, cum]) - np.r_[0, cum]))))
    D = pd.DataFrame(rows)
    D.to_csv(ROOT / "research_out" / "periods_daily.csv", index=False)
    report(D)


def report(D: pd.DataFrame) -> None:
    pn = list(PERIODS)
    yrs = pn[:5]
    print("\n===== 해마다 가격 변화 (%) =====")
    print(D.groupby(["종목", "기간"])["가격변화"].first().unstack()[pn].round(1).to_string())
    agg = D.groupby(["기간", "방향", "진입", "필터", "청산"]).agg(R=("R", "sum"), 거래=("거래", "sum"), 달러=("달러", "sum"),
                                                           플러스종목=("R", lambda x: int((x > 0).sum()))).reset_index()
    print("\n===== 해마다 전체 그림 (3종목 합, R = 위험 1단위 기준) =====")
    s = agg[agg.거래 > 0].groupby(["기간", "방향"]).agg(플러스비율=("R", lambda x: (x > 0).mean() * 100), 평균R=("R", "mean"), 평균거래=("거래", "mean"))
    print(s.unstack("방향").reindex(pn).round(1).to_string())
    print("\n===== 지금 전략 형태별 해마다 성적 (3종목 각각 R · 거래 수) =====")
    for side, en, fn, ex, nm in CURRENT:
        x = D[(D.방향 == side) & (D.진입 == en) & (D.필터 == fn) & (D.청산 == ex)]
        print(f"  ▶ {nm} ({en}/{fn}/{ex})")
        for c in ("NQ", "GC", "CL"):
            y = x[x.종목 == c].set_index("기간")
            print(f"     {c}  " + " · ".join(f"{p.split(' ')[0]} {y.loc[p, 'R']:+.1f}R({int(y.loc[p, '거래'])})" for p in pn))
    P = agg[agg.기간.isin(yrs)].pivot_table(index=["방향", "진입", "필터", "청산"], columns="기간", values="R").reindex(columns=yrs).fillna(0)
    N = agg[agg.기간.isin(yrs)].pivot_table(index=["방향", "진입", "필터", "청산"], columns="기간", values="거래").reindex(columns=yrs).fillna(0)
    print("\n===== 다섯 해 중 플러스인 해 수 (조합 분포) =====")
    cnt = (P > 0).sum(axis=1)
    for side in ("롱", "숏"):
        print(f"  {side}: " + " · ".join(f"{k}해 {v}개" for k, v in cnt.loc[side].value_counts().sort_index().items()))
    good = P[(cnt >= 4) & (N.sum(axis=1) >= 15)].assign(합=lambda d: d.sum(axis=1), 플러스해=cnt).sort_values("합", ascending=False)
    print("\n===== 다섯 해 중 4해 이상 플러스 (5년 거래 15회 이상) =====")
    print(good.head(15).round(1).to_string())
    a = agg[agg.기간 == "4~5년 전체"]
    for side in ("롱", "숏"):
        x = a[a.방향 == side]
        print(f"\n  ▶ {side} 4~5년 전체: 플러스 {(x.R > 0).mean() * 100:.0f}% · 3종목 모두 플러스 {int((x.플러스종목 == 3).sum())}개 · 상위 6")
        print(x.sort_values("R", ascending=False).head(6)[["진입", "필터", "청산", "거래", "R", "달러", "플러스종목"]].round(1).to_string(index=False))


if __name__ == "__main__":
    main()
