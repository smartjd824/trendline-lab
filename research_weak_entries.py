"""'힘이 약한 매수'를 다루는 방법 세 가지 시험 (research_loss_all_assets 후속).

1. 주식·코인 순위 기준: 빈 칸에 넣을 후보를 120일 수익률(지금) 대신 20선 기울기 · 20선 이격 · 20일 수익률÷변동성 · 섞기(120일+20선 기울기)
2. 주식·코인 약한 매수 쉬기(~WK): 20선 이격 < 0.5 ATR 또는 20선 5일 기울기 < 0.25% 이면 매수 안 함 (칸은 더 강한 종목이 채움)
   — 포트폴리오 전체 재시뮬레이션, 기간 P1 2020-03~2021 · P2 2022~23 · P3 2024~
3. 선물: 약한 매수는 1계약, 나머지 2계약 (vs 모두 2계약 / 약한 매수 쉬기) — 일봉 25년 · 1시간봉 2년 거래 기록(loss_all_trades.csv)
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

PER = [("P1 2020~21", "2020-03-01", "2022-01-01"), ("P2 2022~23", "2022-01-01", "2024-01-01"), ("P3 2024~", "2024-01-01", "2027-01-01")]
VARIANTS = [("MOM", ""), ("S20", ""), ("D20", ""), ("Z20", ""), ("MIX", ""), ("MOM", "WK"), ("MIX", "WK")]
VK = {("MOM", ""): "지금 (120일 수익률 순)", ("S20", ""): "20선 기울기 순", ("D20", ""): "20선 이격 순", ("Z20", ""): "20일 수익률÷변동성 순",
      ("MIX", ""): "섞기 (120일+20선 기울기)", ("MOM", "WK"): "지금 + 약한 매수 쉬기", ("MIX", "WK"): "섞기 + 약한 매수 쉬기"}


def stocks() -> pd.DataFrame:
    from config import ROTATION_CANDIDATES, ROTATION_RULES
    from strategy_lab import Cfg, Lab, simulate, stats
    from backend.rotation import COST
    lab = Lab()
    rows = []
    for m, spec in ROTATION_RULES.items():
        p = lab.panel(m, "2020-03-01", "2026-12-31")
        cal = pd.to_datetime(p["cal"])
        k, cost, ppy = spec["slots"], COST[m], p["ppy"]
        done = set()
        for cid, c in ROTATION_CANDIDATES.items():
            if c.get("mix") or c["rules"][m] in done:
                continue
            done.add(c["rules"][m])
            for rank, mod in VARIANTS:
                rule = c["rules"][m]
                if mod:
                    e, rest = rule.split("|", 1)
                    rule = f"{e}~{mod}|{rest}"
                r = simulate(p, Cfg.parse(rule), k, cost, rank=rank)["r"]
                rec = dict(시장=m, 후보=c["label"], 방식=VK[(rank, mod)])
                allst = stats(r, ppy)
                rec.update(전체_연=allst["cagr"], 전체_샤프=allst["sharpe"], 전체_낙폭=allst["mdd"])
                for nm, a, b in PER:
                    msk = np.asarray((cal >= a) & (cal < b))
                    st = stats(r[msk], ppy)
                    rec[f"{nm}_연"], rec[f"{nm}_샤프"] = st["cagr"], st["sharpe"]
                rows.append(rec)
        print(m, "완료", flush=True)
    return pd.DataFrame(rows)


def futures() -> pd.DataFrame:
    T = pd.read_csv(ROOT / "research_out" / "loss_all_trades.csv")
    T = T[T.그룹.str.startswith("선물")].copy()
    T["약함"] = ((T.d20 < 0.5) | (T.s20 < 0.25)).fillna(False)
    rows = []
    for (g, per), G in T.groupby(["그룹", "기간"]):
        G = G.sort_values("날짜")
        for nm, w in (("모두 2계약", np.full(len(G), 2.0)), ("약한 매수 1계약", np.where(G.약함, 1.0, 2.0)), ("약한 매수 쉬기", np.where(G.약함, 0.0, 2.0))):
            pnl = G.R.to_numpy() * w
            cum = np.cumsum(pnl)
            dd = float(np.max(np.maximum.accumulate(np.r_[0, cum]) - np.r_[0, cum]))
            rows.append(dict(그룹=g, 기간=per, 방식=nm, 거래=int((w > 0).sum()), 약한비율=G.약함.mean() * 100, 합R=pnl.sum(), 최대손실R=dd,
                             비율=pnl.sum() / dd if dd else np.nan, 위험당R=pnl.sum() / w.sum() if w.sum() else np.nan))
    return pd.DataFrame(rows)


def main() -> None:
    pd.set_option("display.width", 280); pd.set_option("display.max_rows", 400)
    S = stocks()
    S.to_csv(ROOT / "research_out" / "weak_entries_stocks.csv", index=False)
    base = S[S.방식 == VK[("MOM", "")]].set_index(["시장", "후보"])
    print("\n################ 1·2. 주식·코인 순환 포트폴리오 ################")
    pcols = [f"{nm}_샤프" for nm, _, _ in PER]
    summ = []
    for v in S.방식.unique():
        if v == VK[("MOM", "")]:
            continue
        x = S[S.방식 == v].set_index(["시장", "후보"])
        d = x[pcols + ["전체_샤프", "전체_연", "전체_낙폭"]] - base[pcols + ["전체_샤프", "전체_연", "전체_낙폭"]]
        summ.append(dict(방식=v, **{f"{c.split('_')[0]} 샤프 좋아진 비율": (d[c] > 0).mean() * 100 for c in pcols},
                         세기간모두좋아짐=((d[pcols] > 0).all(axis=1)).mean() * 100, 전체샤프변화=d.전체_샤프.mean(), 전체연복리변화=d.전체_연.mean(),
                         낙폭변화=d.전체_낙폭.mean()))
        print(f"\n▶ {v} — 시장별 평균 변화 (지금 대비)")
        print(d.groupby(level=0).mean().round(2).to_string())
    print("\n===== 방식별 요약 (후보 규칙 18개 × 지금 대비) =====")
    print(pd.DataFrame(summ).round(2).to_string(index=False))
    print("\n===== 현재 규칙만 (시장별) =====")
    cur = S[S.후보 == "현재 규칙"][["시장", "방식", "전체_연", "전체_샤프", "전체_낙폭"] + [f"{nm}_연" for nm, _, _ in PER] + pcols]
    print(cur.round(2).to_string(index=False))
    Fu = futures()
    Fu.to_csv(ROOT / "research_out" / "weak_entries_futures.csv", index=False)
    print("\n################ 3. 선물: 약한 매수 비중 ################")
    print(Fu.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
