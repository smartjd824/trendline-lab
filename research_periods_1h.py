"""기간을 바꿔 다시 — 1년 전·2년 전 같은 시기와 최근 1년·2년 전체 (1시간봉, 롱·숏 모두).

5분봉은 최근 약 88일만 있어 1년 전·2년 전은 1시간봉으로만 가능 (저장된 1시간봉 2024-07~, 월물 보정).
기간: 2년 전 같은 시기 2024-09-22~12-14 / 1년 전 같은 시기 2025-09-22~12-14 / 최근 같은 시기 2026-09-22~12-14
      최근 1년 2025-12-14~ / 최근 2년 전체 2024-09-22~
전략: research_short_grid의 진입 10 × 필터 4 × 청산 7, 롱(가격 뒤집어 적용)·숏 (research_5m_all과 같은 방식)
+ 지금 쓰는 전략(기울기·사다리·120선 회복 롱 + 숏 시험 전략) 기간별 성적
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

STORE = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "futures_out" / "futures" / "store"
TF = dict(brk=(50, 100), long=1000, month=480, time=48, warm=1000)
TS = lambda s: int(pd.Timestamp(s, tz="UTC").timestamp())  # noqa: E731
PERIODS = {"2년 전 (24.09~12)": (TS("2024-09-22"), TS("2024-12-15")), "1년 전 (25.09~12)": (TS("2025-09-22"), TS("2025-12-15")),
           "최근 (26.09~12)": (TS("2026-09-22"), TS("2026-12-15")), "최근 1년": (TS("2025-12-14"), TS("2027-01-01")),
           "최근 2년 전체": (TS("2024-09-22"), TS("2027-01-01"))}
CURRENT = [("롱", "SLP", "200선↓", "S20", "기울기형 롱"), ("롱", "DC_SET", "없음", "LAD", "사다리 롱"), ("롱", "LOSE120", "없음", "LAD", "120선 회복 롱"),
           ("숏", "DC", "200선↓", "S20", "금 숏(시험) 형태"), ("숏", "X200", "200선↓", "S50", "200선 하향 돌파 숏")]


def main() -> None:
    pd.set_option("display.width", 260); pd.set_option("display.max_rows", 300)
    rows = []
    for spec in E.FUTURES:
        safe = spec["symbol"].replace("=", "_")
        raw = pd.read_csv(STORE / "continuous" / f"{safe}_60m.csv")
        adj, _ = E.apply_rolls(raw[["ts_utc", "open", "high", "low", "close"]], E.detect_rolls(spec, raw, STORE, []))
        c, t = adj["close"].to_numpy(), adj["ts_utc"].to_numpy()
        chg = {}
        for pn, (a, b) in PERIODS.items():
            i, j = np.searchsorted(t, a), min(np.searchsorted(t, b), len(t)) - 1
            chg[pn] = (c[j] / c[i] - 1) * 100
        print(spec["code"], " · ".join(f"{k} {v:+.1f}%" for k, v in chg.items()), flush=True)
        for side, dd in (("롱", mirror(adj)), ("숏", adj)):
            F = features(dd.reset_index(drop=True), TF)
            EN, FI = entries(F, TF), filters(F, TF)
            for (en, s), (fn, f), ex in itertools.product(EN.items(), FI.items(), EXITS):
                tr = sim_short(F, s & f, ex, spec, TF)
                tt = np.array([x["t"] for x in tr]); u = np.array([x["usd"] for x in tr]); r = np.array([x["r"] for x in tr])
                for pn, (a, b) in PERIODS.items():
                    m = (tt >= a) & (tt < b) if len(tt) else np.array([], bool)
                    uu = u[m] if len(u) else u
                    cum = np.cumsum(uu) if len(uu) else np.zeros(1)
                    rows.append(dict(종목=spec["code"], 방향=side, 진입=en, 필터=fn, 청산=ex, 기간=pn, 가격변화=chg[pn], 거래=int(m.sum()),
                                     승률=(uu > 0).mean() * 100 if len(uu) else np.nan, 평균R=r[m].mean() if m.any() else np.nan,
                                     달러=uu.sum(), 최대손실=float(np.max(np.maximum.accumulate(np.r_[0, cum]) - np.r_[0, cum]))))
    D = pd.DataFrame(rows)
    D.to_csv(ROOT / "research_out" / "periods_1h.csv", index=False)
    report(D)


def report(D: pd.DataFrame) -> None:
    pn = list(PERIODS)
    print("\n===== 기간별 가격 변화 =====")
    print(D.groupby(["종목", "기간"])["가격변화"].first().unstack()[pn].round(1).to_string())
    print("\n===== 기간별 전체 그림: 플러스 조합 비율 · 조합 평균 달러 (3종목 합) =====")
    agg = D.groupby(["기간", "방향", "진입", "필터", "청산"]).agg(달러=("달러", "sum"), 거래=("거래", "sum"),
                                                           플러스종목=("달러", lambda x: int((x > 0).sum()))).reset_index()
    s = agg.groupby(["기간", "방향"]).agg(플러스비율=("달러", lambda x: (x > 0).mean() * 100), 평균달러=("달러", "mean"), 평균거래=("거래", "mean"))
    print(s.unstack("방향").reindex(pn).round(1).to_string())
    print("\n===== 지금 전략 형태별 기간 성적 (3종목 각각, 달러 · 거래 수) =====")
    for side, en, fn, ex, nm in CURRENT:
        x = D[(D.방향 == side) & (D.진입 == en) & (D.필터 == fn) & (D.청산 == ex)]
        print(f"  ▶ {nm} ({en}/{fn}/{ex})")
        for c in ("NQ", "GC", "CL"):
            y = x[x.종목 == c].set_index("기간")
            print(f"     {c}  " + " · ".join(f"{p} {y.loc[p, '달러']:+,.0f}({int(y.loc[p, '거래'])})" for p in pn))
    # 기간마다 1등이 바뀌는지: 각 '같은 시기' 상위 조합이 다른 시기에선?
    print("\n===== 같은 시기 세 해: 한 해 상위 5 조합이 다른 해에선 (3종목 합 달러) =====")
    same = pn[:3]
    P = agg[agg.기간.isin(same)].pivot_table(index=["방향", "진입", "필터", "청산"], columns="기간", values="달러")[same]
    for p in same:
        print(f"  ▶ {p} 상위 5")
        print(P.sort_values(p, ascending=False).head(5).round(0).to_string())
    print("  ▶ 세 해 모두 플러스인 조합:", int((P > 0).all(axis=1).sum()), "/", len(P))
    print(P[(P > 0).all(axis=1)].assign(합=lambda d: d.sum(axis=1)).sort_values("합", ascending=False).head(12).round(0).to_string())
    print("\n===== 최근 2년 전체: 3종목 모두 플러스 · 롱/숏 상위 =====")
    a = agg[(agg.기간 == "최근 2년 전체") & (agg.플러스종목 == 3)]
    for side in ("롱", "숏"):
        print(f"  ▶ {side} (조합 {len(a[a.방향 == side])}개)")
        print(a[a.방향 == side].sort_values("달러", ascending=False).head(8)[["진입", "필터", "청산", "거래", "달러"]].round(0).to_string(index=False))
    ad = D[D.기간 == "최근 2년 전체"].pivot_table(index=["방향", "진입", "필터", "청산"], columns="종목", values="달러")
    for side in ("롱", "숏"):
        print(f"  ▶ {side} 진입별 평균 달러 (최근 2년, 종목별)\n" + ad.loc[side].groupby(level=0).mean().round(0).to_string())


if __name__ == "__main__":
    main()
