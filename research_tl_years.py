"""추세선 전략을 해마다 — 3년 전(2023)·2년 전(2024)·1년 전(2025)·최근(2026) (선물 롱·숏).

해 = 12-15 ~ 다음 해 12-14. 일봉은 모든 해, 1시간봉은 자료(2024-07~)가 다 있는 1년 전·최근만.
전략·청산은 research_tl_strategies와 같음 + 기존 전략(일봉 돌파 · 사다리).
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
from research_short_grid import entries as base_entries, features, sim_short  # noqa: E402
from research_tl_strategies import EXITS, TFS, lines, load, sim, tl_entries  # noqa: E402

TS = lambda s: int(pd.Timestamp(s, tz="UTC").timestamp())  # noqa: E731
YEARS = {"3년 전 (2023)": (TS("2022-12-15"), TS("2023-12-15")), "2년 전 (2024)": (TS("2023-12-15"), TS("2024-12-15")),
         "1년 전 (2025)": (TS("2024-12-15"), TS("2025-12-15")), "최근 (2026)": (TS("2025-12-15"), TS("2027-01-01"))}
H_YEARS = ["1년 전 (2025)", "최근 (2026)"]


def main() -> None:
    pd.set_option("display.width", 260); pd.set_option("display.max_rows", 400)
    rows = []
    for tfn, tf in TFS.items():
        yrs = YEARS if tfn == "일봉" else {k: YEARS[k] for k in H_YEARS}
        for spec in E.FUTURES:
            df = load(tfn, spec)
            px = df["close"].to_numpy(); tt = df["ts_utc"].to_numpy()
            chg = {y: (px[min(np.searchsorted(tt, b), len(tt)) - 1] / px[np.searchsorted(tt, a)] - 1) * 100 for y, (a, b) in yrs.items()}
            for side, dd in (("롱", mirror(df).reset_index(drop=True)), ("숏", df)):
                F = features(dd, tf)
                base = base_entries(F, tf)
                strat = {("사다리(기존)", "LADF"): base["DC_SET"], (f"돌파(기존)", "S50"): base[f"BRK{tf['brk'][0]}"]}
                runs = [(nm, ex, sim_short(F, s, ex, spec, tf)) for (nm, ex), s in strat.items()]
                for w in tf["W"]:
                    L = lines(dd, w)
                    for (en, s), ex in itertools.product(tl_entries(F, L).items(), EXITS):
                        runs.append((f"{en}{w}", ex, sim(F, s, ex, spec, tf, L["up"])))
                for en, ex, tr in runs:
                    t = np.array([x["t"] for x in tr]); r = np.array([x["r"] for x in tr]); u = np.array([x["usd"] for x in tr])
                    for y, (a, b) in yrs.items():
                        m = (t >= a) & (t < b) if len(t) else np.array([], bool)
                        rows.append(dict(봉=tfn, 종목=spec["code"], 방향=side, 진입=en, 청산=ex, 해=y, 가격변화=chg[y],
                                         거래=int(m.sum()), R=r[m].sum() if m.any() else 0.0, 달러=u[m].sum() if m.any() else 0.0,
                                         승률=(r[m] > 0).mean() * 100 if m.any() else np.nan))
                print(f"{tfn} {spec['code']} {side} 완료", flush=True)
    D = pd.DataFrame(rows)
    D.to_csv(ROOT / "research_out" / "tl_years.csv", index=False)
    report(D)


def report(D: pd.DataFrame) -> None:
    print("\n===== 해마다 가격 변화 (%) — 일봉 =====")
    print(D[D.봉 == "일봉"].groupby(["종목", "해"])["가격변화"].first().unstack()[list(YEARS)].round(1).to_string())
    FOCUS = [("롱", "돌파(기존)", "S50"), ("롱", "BREAK180", "TLX"), ("롱", "BREAK180", "S50"), ("롱", "FAKE180", "TLX"), ("롱", "FAKE45", "CH3"),
             ("롱", "BREAK45", "CH3"), ("롱", "RETEST180", "CH3"), ("롱", "사다리(기존)", "LADF"), ("숏", "SQZ180", "T2R"), ("숏", "돌파(기존)", "S50")]
    for tfn in ("일봉", "1시간봉"):
        g = D[D.봉 == tfn]
        yrs = list(YEARS) if tfn == "일봉" else H_YEARS
        print(f"\n################ {tfn} ################")
        print("  ▶ 주요 전략 해마다 (3종목 합 R · 거래 수)")
        for side, en, ex in (FOCUS if tfn == "일봉" else [("롱", "사다리(기존)", "LADF"), ("롱", "BREAK150", "LADF"), ("롱", "RETEST150", "LADF"),
                                                         ("롱", "BREAK150", "TLX"), ("롱", "RETEST50", "TLX"), ("롱", "돌파(기존)", "S50"), ("숏", "SQZ150", "CH3")]):
            x = g[(g.방향 == side) & (g.진입 == en) & (g.청산 == ex)]
            s = x.groupby("해").agg(R=("R", "sum"), n=("거래", "sum"))
            per = x.pivot_table(index="종목", columns="해", values="R")
            print(f"   {side} {en}/{ex}: " + " · ".join(f"{y.split(' ')[0]} {s.loc[y, 'R']:+.1f}R({int(s.loc[y, 'n'])})" for y in yrs)
                  + f" · 합 {s.R.sum():+.1f}R")
            print("        " + " | ".join(f"{c}: " + " ".join(f"{per.loc[c, y]:+.1f}" for y in yrs) for c in per.index))
        a = g.groupby(["방향", "진입", "청산", "해"])["R"].sum().unstack()[yrs]
        cnt = (a > 0).sum(axis=1)
        print(f"  ▶ 해마다 플러스인 해 수 (조합 분포, 롱 / 숏)")
        for side in ("롱", "숏"):
            print(f"     {side}: " + " · ".join(f"{k}해 {v}개" for k, v in cnt.loc[side].value_counts().sort_index().items()))
        allp = a[cnt == len(yrs)].assign(합=lambda d: d.sum(axis=1)).sort_values("합", ascending=False)
        print(f"  ▶ 모든 해 플러스 (3종목 합) — 상위 12")
        print(allp.head(12).round(1).to_string())
        # 해마다 순위: 기존 돌파 대비 몇 위
        rk = a.rank(ascending=False)
        if tfn == "일봉":
            print("  ▶ 해마다 순위 (롱·숏 전체 " + str(len(a)) + "개 중)")
            for key in [("롱", "돌파(기존)", "S50"), ("롱", "BREAK180", "TLX"), ("롱", "FAKE180", "TLX")]:
                print(f"     {key[1]}/{key[2]}: " + " · ".join(f"{y.split(' ')[0]} {int(rk.loc[key, y])}위" for y in yrs))


if __name__ == "__main__":
    main()
