"""큰 추세용 추세선 전략을 남기는 방법 — 일봉 롱 (3종목, 25년 + 해마다 2023~2026).

A. 조합: 지금 일봉 돌파(20일 고가) 매수는 그대로, 매도를 반반 — 절반은 50일선 이탈, 절반은 180일 하단 추세선 이탈
B. 가끔 오는 '큰 추세' 알림 후보: 180일 추세선 돌파 / 가짜 이탈 후 복귀 (추세선 매도) + 조건으로 드물게
   조건: 없음 / 200일선 위·상승 / 크게(200일선 위·상승 + 최근 한 달 +5%) / 지금 일봉 돌파와 같은 날(20일 고가도 돌파)
"""
from __future__ import annotations
import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import futures_engine.engine as E  # noqa: E402
from research_futures_short import mirror  # noqa: E402
from research_short_grid import entries as base_entries, features, filters, sim_short  # noqa: E402
from research_tl_strategies import TFS, lines, sim, tl_entries  # noqa: E402

TF = TFS["일봉"]
TS = lambda s: int(pd.Timestamp(s, tz="UTC").timestamp())  # noqa: E731
YEARS = {"2023": (TS("2022-12-15"), TS("2023-12-15")), "2024": (TS("2023-12-15"), TS("2024-12-15")),
         "2025": (TS("2024-12-15"), TS("2025-12-15")), "2026": (TS("2025-12-15"), TS("2027-01-01"))}


def summ(name, code, tr, w=1.0):
    t = np.array([x["t"] for x in tr]); r = np.array([x["r"] for x in tr]) * w
    rec = dict(전략=name, 종목=code, 거래=len(r), 연간거래=len(r) / 25, R=r.sum(), 평균R=r.mean() if len(r) else np.nan,
               승률=(r > 0).mean() * 100 if len(r) else np.nan)
    cum = np.cumsum(r) if len(r) else np.zeros(1)
    rec["최대손실R"] = float(np.max(np.maximum.accumulate(np.r_[0, cum]) - np.r_[0, cum]))
    yrs = pd.Series(r, index=pd.to_datetime(t, unit="s").year) if len(r) else pd.Series(dtype=float)
    ys = yrs.groupby(level=0).sum()
    rec["플러스해"] = f"{int((ys > 0).sum())}/{len(ys)}"
    for y, (a, b) in YEARS.items():
        m = (t >= a) & (t < b) if len(t) else np.array([], bool)
        rec[y] = r[m].sum() if m.any() else 0.0
    return rec, (t, r)


def main():
    pd.set_option("display.width", 260); pd.set_option("display.max_rows", 200)
    rows = []
    for spec in E.FUTURES:
        df = E.yahoo_history(spec["symbol"], "max", "1d").iloc[:-1].reset_index(drop=True)
        dd = mirror(df).reset_index(drop=True)
        F = features(dd, TF)
        base, FI = base_entries(F, TF), filters(F, TF)
        L = lines(dd, 180)
        tl = tl_entries(F, L)
        brk20 = base["BRK20"]
        # A. 조합 (반반)
        a1 = sim_short(F, brk20, "S50", spec, TF)
        a2 = sim(F, brk20, "TLX", spec, TF, L["up"])
        rows.append(summ("지금 일봉 돌파 (50일선 매도)", spec["code"], a1)[0])
        rows.append(summ("지금 돌파 + 추세선 매도 (전부)", spec["code"], a2)[0])
        h1, h2 = summ("x", spec["code"], a1, 0.5)[1], summ("x", spec["code"], a2, 0.5)[1]
        t = np.r_[h1[0], h2[0]]; r = np.r_[h1[1], h2[1]]; o = np.argsort(t)
        tr = [dict(t=int(t[i]), r=float(r[i])) for i in o]
        rec = summ("⭐ 돌파 + 반반 매도 (50일선 · 추세선)", spec["code"], tr)[0]
        rec["거래"] = len(a1); rec["연간거래"] = len(a1) / 25
        rows.append(rec)
        # B. 큰 추세 알림 후보
        conds = {"조건 없음": np.ones(len(brk20), bool), "200일선 위·상승": FI["200선↓"], "크게 상승 중": FI["크게↓"],
                 "20일 고가도 돌파": pd.Series(brk20.astype(float)).rolling(3, min_periods=1).max().to_numpy() > 0}
        for en, nm in (("BREAK", "180일 추세선 돌파"), ("FAKE", "가짜 이탈 후 복귀")):
            for cn, cm in conds.items():
                rows.append(summ(f"{nm} · {cn}", spec["code"], sim(F, tl[en] & cm, "TLX", spec, TF, L["up"]))[0])
        print(spec["code"], "완료", flush=True)
    D = pd.DataFrame(rows)
    D.to_csv(ROOT / "research_out" / "tl_combo.csv", index=False)
    g = D.groupby("전략", sort=False).agg(거래=("거래", "sum"), 연간거래=("연간거래", "sum"), R=("R", "sum"), 최대손실R=("최대손실R", "sum"),
                                       **{y: (y, "sum") for y in YEARS})
    g["평균R"] = g.R / g.거래
    print("\n===== 3종목 합 (25년 + 해마다) =====")
    print(g.round(2).to_string())
    print("\n===== 종목별 =====")
    print(D[["전략", "종목", "거래", "연간거래", "평균R", "R", "최대손실R", "플러스해"] + list(YEARS)].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
