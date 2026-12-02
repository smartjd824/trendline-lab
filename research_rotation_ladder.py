"""주식·코인 순환 포트폴리오에 선물에서 찾은 '사다리'·'120선 회복' 전략 적용 (일봉).

매수: 지금 규칙 / LGC(준비+20↗40 골든크로스) / RC120(120선 아래 10일→3일 버팀) / RC120_10_5 / RC120_3_3
매도: 지금 규칙 / LAD(30→100→250 계단식 + 비상 손절 4ATR)
지수 필터: 없음(--) / RG@TL(신규 매수만 막음) / RGX@TL(지수 나쁘면 전부 정리)
기간: 전체 2020-03~, 학습 ~2024-11, 시험(고를 때 안 본) 2024-12~2026-11. 승률·1회 평균은 실제 매수→매도 기록.
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from config import ROTATION_RULES  # noqa: E402
from strategy_lab import Cfg, Lab, bnh, stats  # noqa: E402
from backend.rotation import COST  # noqa: E402
from research_rotation_holdout import trade_stats  # noqa: E402

FULL, TRAIN, TEST = ("2020-03-01", "2026-12-31"), ("2020-03-01", "2024-11-30"), ("2024-12-01", "2026-11-30")


def main() -> None:
    pd.set_option("display.width", 280); pd.set_option("display.max_colwidth", 34)
    lab = Lab()
    rows = []
    for m, spec in ROTATION_RULES.items():
        cur = Cfg.parse(spec["rule"])
        k, cost = spec["slots"], COST[m]
        P = {n: lab.panel(m, *w) for n, w in (("전체", FULL), ("학습", TRAIN), ("시험", TEST))}
        B = {n: stats(bnh(p, cost), p["ppy"]) for n, p in P.items()}
        rows.append(dict(시장=m, 규칙="단순보유", 구분="기준", **{f"{n}_연복리": B[n]["cagr"] for n in P}, **{f"{n}_낙폭": B[n]["mdd"] for n in P}))
        entries = [cur.entry, "LGC", "RC120", "RC120_10_5", "RC120_3_3"]
        exits = [cur.exit, "LAD"]
        regs = [("--", "MA200"), ("RG", "TL"), ("RGX", "TL")]
        for e, x, (r, d) in itertools.product(entries, exits, regs):
            cfg = Cfg(e, x, r, d)
            rec = dict(시장=m, 규칙=cfg.label(), 구분="지금 규칙" if cfg == cur else ("사다리" if e == "LGC" and x == "LAD" else "120회복" if e.startswith("RC") and x == "LAD" else "조합"))
            for n, p in P.items():
                t = trade_stats(p, cfg, k, cost)
                rec.update({f"{n}_연복리": t["cagr"], f"{n}_낙폭": t["mdd"], f"{n}_샤프": t["sharpe"], f"{n}_승률": t["win"], f"{n}_1회": t["avg"], f"{n}_거래": t["n"]})
            rows.append(rec)
        print(f"{m} 완료", flush=True)
    D = pd.DataFrame(rows)
    out = ROOT / "research_out"
    out.mkdir(exist_ok=True)
    D.to_csv(out / "rotation_ladder.csv", index=False)
    cols = ["규칙", "구분", "전체_연복리", "전체_낙폭", "전체_샤프", "전체_승률", "전체_1회", "학습_연복리", "학습_샤프", "시험_연복리", "시험_낙폭", "시험_샤프", "시험_승률", "시험_거래"]
    for m, g in D.groupby("시장", sort=False):
        print(f"\n===== {m} =====")
        b = g[g.규칙 == "단순보유"].iloc[0]
        print(f"  단순보유: 전체 연 {b['전체_연복리']:+.1f}% (낙폭 {b['전체_낙폭']:.0f}%) · 학습 연 {b['학습_연복리']:+.1f}% · 시험 연 {b['시험_연복리']:+.1f}% (낙폭 {b['시험_낙폭']:.0f}%)")
        gg = g[g.규칙 != "단순보유"]
        show = pd.concat([gg[gg.구분 == "지금 규칙"], gg[gg.구분.isin(["사다리", "120회복"])].sort_values("학습_샤프", ascending=False).head(6)])
        print(show[cols].round(1).to_string(index=False))


if __name__ == "__main__":
    main()
