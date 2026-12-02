"""순환 모의 포트폴리오에 골든크로스(임박/발생) 매수를 넣어 모든 조합 비교.

- 시장별 실제 운용과 같은 칸 수·비용, 신호 종가 판단 → 다음 날 시가 체결, 120일 모멘텀 순으로 빈 칸 채움
- 매수 10가지 × 매도 6가지 × 지수 필터 2가지 = 시장당 120개
- 견고성: 앞 기간(2020-03~2023-06) · 뒤 기간(2023-07~) 따로 계산 → 두 기간 샤프 중 낮은 값으로 순위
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

FULL = ("2020-03-01", "2026-12-31")
H1 = ("2020-03-01", "2023-06-30")
H2 = ("2023-07-01", "2026-12-31")


def main() -> None:
    lab = Lab()
    rows = []
    for m, spec in ROTATION_RULES.items():
        cur = Cfg.parse(spec["rule"])
        k = spec["slots"]
        cost = COST[m]
        entries = [cur.entry, "SLOPE", "ORD5_20_40", "GCI", "GC40", "GCI+SLOPE", "GC40+SLOPE",
                   f"GCI+{cur.entry}", f"GC40+{cur.entry}", "GCI+GC40"]
        exits = list(dict.fromkeys([cur.exit, "SLP2", "S20N", "MA20x3", "MA50x2", "SLOW"]))
        regs = [("RGX", "TL"), ("RG", "TL")]
        P = {w: lab.panel(m, *w) for w in (FULL, H1, H2)}
        B = {w: stats(bnh(P[w], cost), P[w]["ppy"]) for w in P}
        rows.append(dict(시장=m, 규칙="단순보유(동일비중)", 현재규칙=False, **{f"{n}_{key}": B[w][key] for n, w in (("전체", FULL), ("앞", H1), ("뒤", H2)) for key in ("cagr", "mdd", "sharpe")}))
        for e, x, (r, d) in itertools.product(entries, exits, regs):
            cfg = Cfg(e, x, r, d)
            rec = dict(시장=m, 규칙=cfg.label(), 현재규칙=(cfg == cur))
            for n, w in (("전체", FULL), ("앞", H1), ("뒤", H2)):
                sim = simulate(P[w], cfg, k, cost)
                st = stats(sim["r"], P[w]["ppy"])
                rec.update({f"{n}_{key}": st[key] for key in ("cagr", "mdd", "sharpe")})
                if n == "전체":
                    rec["거래"] = sim["trades"]
                    rec["투자비중"] = sim["expo"]
            rows.append(rec)
        print(f"{m} 완료 ({len(entries) * len(exits) * len(regs)}개)", flush=True)
    res = pd.DataFrame(rows)
    out = ROOT / "research_out"
    out.mkdir(exist_ok=True)
    res.to_csv(out / "rotation_gc.csv", index=False)


if __name__ == "__main__":
    main()
