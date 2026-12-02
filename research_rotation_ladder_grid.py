"""주식·코인 순환 포트폴리오: 120선 회복의 '기준선'과 사다리 매도선 숫자를 줄여 가며 비교 (일봉).

매수: RC{w}_{아래}_{버팀} (w ∈ 20,40,60,80,120 · 아래/버팀 ∈ 3/3, 10/3) + LGC(사다리 매수) + 지금 규칙 매수
매도: LAD_{a}_{b}_{c} (10-30-60, 20-40-80, 20-50-100, 30-60-120, 30-100-250) + 지금 규칙 매도
지수 필터: 없음 / RGX@TL
고르는 기준: 학습(2020-03~2024-11) 샤프 → 시험(2024-12~2026-11, 고를 때 안 봄)으로 확인
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from config import ROTATION_RULES  # noqa: E402
from strategy_lab import Cfg, Lab, bnh, simulate, stats  # noqa: E402
from backend.rotation import COST  # noqa: E402
from research_rotation_holdout import trade_stats  # noqa: E402

TRAIN, TEST = ("2020-03-01", "2024-11-30"), ("2024-12-01", "2026-11-30")
RCW = [20, 40, 60, 80, 120]
BH = [(3, 3), (10, 3)]
LADS = ["LAD_10_30_60", "LAD_20_40_80", "LAD_20_50_100", "LAD_30_60_120", "LAD_30_100_250"]


def main() -> None:
    pd.set_option("display.width", 280); pd.set_option("display.max_rows", 200)
    lab = Lab()
    rows = []
    for m, spec in ROTATION_RULES.items():
        cur = Cfg.parse(spec["rule"])
        k, cost = spec["slots"], COST[m]
        ptr, pte = lab.panel(m, *TRAIN), lab.panel(m, *TEST)
        entries = [cur.entry, "LGC"] + [f"RC{w}_{b}_{h}" for w in RCW for b, h in BH]
        exits = [cur.exit] + LADS
        regs = [("--", "MA200"), ("RGX", "TL")]
        for e, x, (r, d) in itertools.product(entries, exits, regs):
            cfg = Cfg(e, x, r, d)
            a = stats(simulate(ptr, cfg, k, cost)["r"], ptr["ppy"])
            b = trade_stats(pte, cfg, k, cost)
            rows.append(dict(시장=m, 매수=e, 매도=x, 필터=r, 지금규칙=(cfg == cur), 학습_연복리=a["cagr"], 학습_낙폭=a["mdd"], 학습_샤프=a["sharpe"],
                             시험_연복리=b["cagr"], 시험_낙폭=b["mdd"], 시험_샤프=b["sharpe"], 시험_승률=b["win"], 시험_거래=b["n"]))
        bt, be = stats(bnh(ptr, cost), ptr["ppy"]), stats(bnh(pte, cost), pte["ppy"])
        rows.append(dict(시장=m, 매수="단순보유", 매도="", 필터="", 지금규칙=False, 학습_연복리=bt["cagr"], 학습_낙폭=bt["mdd"], 학습_샤프=bt["sharpe"],
                         시험_연복리=be["cagr"], 시험_낙폭=be["mdd"], 시험_샤프=be["sharpe"]))
        print(f"{m} 완료 ({len(entries) * len(exits) * len(regs)}개)", flush=True)
    D = pd.DataFrame(rows)
    D.to_csv(ROOT / "research_out" / "rotation_ladder_grid.csv", index=False)
    cols = ["매수", "매도", "필터", "학습_연복리", "학습_낙폭", "학습_샤프", "시험_연복리", "시험_낙폭", "시험_샤프", "시험_승률", "시험_거래"]
    for m, g in D.groupby("시장", sort=False):
        print(f"\n================ {m} ================")
        base = pd.concat([g[g.매수 == "단순보유"], g[g.지금규칙]])
        print(base[cols].round(2).to_string(index=False))
        new = g[(g.매수 != "단순보유") & ~g.지금규칙]
        print("  ▶ 학습 기간 샤프 상위 8 → 시험 기간 성적")
        print(new.sort_values("학습_샤프", ascending=False).head(8)[cols].round(2).to_string(index=False))
        rc = new[new.매수.str.startswith("RC") & new.매도.str.startswith("LAD")].copy()
        rc["기준선"] = rc.매수.str.extract(r"RC(\d+)_").astype(int)
        print("  ▶ 120선 회복 '기준선'별 평균 (사다리 매도 · 모든 조합 평균): 학습 샤프 / 시험 샤프 / 시험 연복리")
        print(rc.groupby("기준선")[["학습_샤프", "시험_샤프", "시험_연복리"]].mean().round(2).T.to_string())
        ld = new[new.매도.str.startswith("LAD")]
        print("  ▶ 사다리 매도선별 평균 (모든 매수 평균): 학습 샤프 / 시험 샤프 / 시험 연복리")
        print(ld.groupby("매도")[["학습_샤프", "시험_샤프", "시험_연복리"]].mean().round(2).T.to_string())
        cur_te = g[g.지금규칙]["시험_샤프"].iloc[0]
        print(f"  ▶ 새 조합 {len(new)}개 중 시험 기간 샤프가 지금 규칙({cur_te:.2f})보다 높은 비율: {(new.시험_샤프 > cur_te).mean() * 100:.0f}% · "
              f"학습-시험 순위 상관 {new[['학습_샤프', '시험_샤프']].corr(method='spearman').iloc[0, 1]:+.2f}")


if __name__ == "__main__":
    main()
