"""수익률 올리기 아이디어 1~3 시험 — 주식·코인 순환 포트폴리오 (각 시장 현재 규칙).

1. 집중: 칸 수 (5 / 8 / 10 / 15 / 20 / 30)
2. 순위 기준: 120일 수익률(지금) · 60일 수익률 · 52주 최고가 근접 · 20선 이격 · 20선 기울기 · 20일 수익률÷변동성 · 섞기
3. 강한 장 비중 확대: 지수가 50일선 위·상승(MA50 필터)일 때만 1.3배 / 1.5배 (빌린 몫 연 5% 이자) — 그 밖엔 1배
기간: P1 2020-03~2021 · P2 2022~23 · P3 2024~ (세 기간 모두 좋아져야 인정)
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
from config import ROTATION_RULES  # noqa: E402
from strategy_lab import Cfg, Lab, simulate, stats  # noqa: E402
from backend.rotation import COST  # noqa: E402

PER = [("P1", "2020-03-01", "2022-01-01"), ("P2", "2022-01-01", "2024-01-01"), ("P3", "2024-01-01", "2027-01-01")]
RANKS = {"MOM": "120일 수익률(지금)", "MOM60": "60일 수익률", "HI52": "52주 최고가 근접", "D20": "20선 이격", "S20": "20선 기울기", "Z20": "20일 수익률÷변동성", "MIX": "섞기"}
SLOTS = [5, 8, 10, 15, 20, 30]


def rec(m, kind, name, r, cal, ppy):
    out = dict(시장=m, 종류=kind, 방식=name)
    a = stats(r, ppy)
    out.update(연=a["cagr"], 샤프=a["sharpe"], 낙폭=a["mdd"])
    for nm, s, e in PER:
        msk = np.asarray((cal >= s) & (cal < e))
        st = stats(r[msk], ppy)
        out[f"{nm}_연"], out[f"{nm}_샤프"] = st["cagr"], st["sharpe"]
    return out


def main() -> None:
    pd.set_option("display.width", 260); pd.set_option("display.max_rows", 300)
    lab = Lab()
    rows = []
    for m, spec in ROTATION_RULES.items():
        p = lab.panel(m, "2020-03-01", "2026-12-31")
        cal = pd.to_datetime(p["cal"])
        cfg, k0, cost, ppy = Cfg.parse(spec["rule"]), spec["slots"], COST[m], p["ppy"]
        base = simulate(p, cfg, k0, cost)["r"]
        rows.append(rec(m, "기준", f"지금 ({k0}칸 · 120일 수익률 순)", base, cal, ppy))
        for k in SLOTS:
            if k != k0:
                rows.append(rec(m, "1 집중", f"{k}칸", simulate(p, cfg, k, cost)["r"], cal, ppy))
        for rk, nm in RANKS.items():
            if rk != "MOM":
                rows.append(rec(m, "2 순위", nm, simulate(p, cfg, k0, cost, rank=rk)["r"], cal, ppy))
        strong = p["regimes"]["MA50"]
        sig = np.r_[False, strong[:-1]]            # 전날 판단 → 오늘 비중
        for lev in (1.3, 1.5):
            w = np.where(sig, lev, 1.0)
            r = base * w - np.where(sig, (lev - 1) * 0.05 / ppy, 0.0)
            rows.append(rec(m, "3 강한 장 확대", f"지수 50일선 위·상승이면 {lev}배", r, cal, ppy))
        rows.append(rec(m, "3 강한 장 확대", "항상 1.3배 (비교)", base * 1.3 - 0.3 * 0.05 / ppy, cal, ppy))
        print(m, "완료", flush=True)
    D = pd.DataFrame(rows)
    D.to_csv(ROOT / "research_out" / "return_boost.csv", index=False)
    cols = ["종류", "방식", "연", "샤프", "낙폭", "P1_연", "P2_연", "P3_연", "P1_샤프", "P2_샤프", "P3_샤프", "세기간"]
    for m, g in D.groupby("시장", sort=False):
        b = g[g.종류 == "기준"].iloc[0]
        g = g.copy()
        g["세기간"] = [("✅" if all(r[f"{n}_샤프"] > b[f"{n}_샤프"] for n, _, _ in PER) else "") + ("📈" if all(r[f"{n}_연"] > b[f"{n}_연"] for n, _, _ in PER) else "")
                     for _, r in g.iterrows()]
        print(f"\n================ {m} ================  (✅ 세 기간 모두 샤프↑ · 📈 세 기간 모두 연복리↑)")
        print(g[cols].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
