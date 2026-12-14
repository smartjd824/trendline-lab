"""주식·코인 순환 포트폴리오: 모든 후보 규칙에 '상단 추세선 돌파 이후에만 매수' 조건을 붙이면? (일봉)

추세선 = 종목별 고가 바깥 접선 (단기 45일 · 장기 180일, 사이트 차트와 같음)
조건: 없음 / TLS20 단기선 돌파가 최근 20일 안 / TLL20 장기선 / TLA20 둘 중 하나 / TLD20 하락 중인 선 돌파(반전)만 / TLA60 둘 중 하나 최근 60일
규칙: 현재·이전·E 사다리·A 기울기·C 정배열 (시장별)
기간: 학습 2020-03~2024-11 / 시험 2024-12~ (고를 때 안 봄) · 시험 기간 승률은 실제 매수→매도 기록
(주식은 롱만 — 순환 포트폴리오는 공매도를 하지 않음)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from config import ROTATION_CANDIDATES, ROTATION_RULES  # noqa: E402
from strategy_lab import Cfg, Lab, bnh, simulate, stats  # noqa: E402
from backend.rotation import COST  # noqa: E402
from research_rotation_holdout import trade_stats  # noqa: E402

START, SPLIT, END = "2020-03-01", "2024-12-01", "2026-12-31"
MODS = ["", "TLS20", "TLL20", "TLA20", "TLD20", "TLA60"]
MOD_KO = {"": "조건 없음 (지금)", "TLS20": "단기선 돌파 20일 안", "TLL20": "장기선 돌파 20일 안", "TLA20": "단기·장기 중 하나 20일 안",
          "TLD20": "하락 추세선 돌파(반전)만 20일 안", "TLA60": "단기·장기 중 하나 60일 안"}


def with_mod(rule: str, mod: str) -> str:
    if not mod:
        return rule
    e, rest = rule.split("|", 1)
    return f"{e}~{mod}|{rest}"


def main() -> None:
    pd.set_option("display.width", 260); pd.set_option("display.max_rows", 300)
    lab = Lab()
    rows = []
    for m, spec in ROTATION_RULES.items():
        p = lab.panel(m, START, END)
        pte = lab.panel(m, SPLIT, END)
        cal = pd.to_datetime(p["cal"])
        tr_mask = np.asarray(cal < SPLIT)
        k, cost, ppy = spec["slots"], COST[m], p["ppy"]
        b = bnh(p, cost)
        rows.append(dict(시장=m, 규칙="단순보유", 조건="", 학습_연=stats(b[tr_mask], ppy)["cagr"], 학습_샤프=stats(b[tr_mask], ppy)["sharpe"],
                         시험_연=stats(b[~tr_mask], ppy)["cagr"], 시험_샤프=stats(b[~tr_mask], ppy)["sharpe"], 시험_낙폭=stats(b[~tr_mask], ppy)["mdd"]))
        done = set()
        for cid, c in ROTATION_CANDIDATES.items():
            if c.get("mix") or c["rules"][m] in done:
                continue
            done.add(c["rules"][m])
            for mod in MODS:
                rule = with_mod(c["rules"][m], mod)
                cfg = Cfg.parse(rule)
                r = simulate(p, cfg, k, cost)["r"]
                a, t = stats(r[tr_mask], ppy), stats(r[~tr_mask], ppy)
                ts_ = trade_stats(pte, cfg, k, cost)
                rows.append(dict(시장=m, 규칙=c["label"], 조건=mod, 학습_연=a["cagr"], 학습_샤프=a["sharpe"], 학습_낙폭=a["mdd"],
                                 시험_연=t["cagr"], 시험_샤프=t["sharpe"], 시험_낙폭=t["mdd"], 시험_승률=ts_["win"], 시험_거래=ts_["n"], 시험_1회=ts_["avg"]))
        print(f"{m} 완료", flush=True)
    D = pd.DataFrame(rows)
    D.to_csv(ROOT / "research_out" / "tl_filter_stocks.csv", index=False)
    cols = ["규칙", "조건", "학습_연", "학습_샤프", "학습_낙폭", "시험_연", "시험_샤프", "시험_낙폭", "시험_승률", "시험_거래", "시험_1회"]
    for m, g in D.groupby("시장", sort=False):
        print(f"\n================ {m} ================")
        print(g[cols].round(2).to_string(index=False))
    x = D[D.규칙 != "단순보유"].copy()
    base = x[x.조건 == ""].set_index(["시장", "규칙"])
    x = x[x.조건 != ""].join(base[["학습_샤프", "시험_샤프", "시험_연", "시험_낙폭"]], on=["시장", "규칙"], rsuffix="_기존")
    x["학습_샤프차"] = x.학습_샤프 - x.학습_샤프_기존
    x["시험_샤프차"] = x.시험_샤프 - x.시험_샤프_기존
    x["시험_연차"] = x.시험_연 - x.시험_연_기존
    x["시험_낙폭차"] = x.시험_낙폭 - x.시험_낙폭_기존
    print("\n===== 조건별 평균 변화 (모든 시장·규칙) — 샤프·연복리 + 면 좋아짐, 낙폭 + 면 줄어듦 =====")
    s = x.groupby("조건")[["학습_샤프차", "시험_샤프차", "시험_연차", "시험_낙폭차"]].mean()
    s["학습 좋아진 비율"] = x.groupby("조건").apply(lambda g: (g.학습_샤프차 > 0).mean() * 100)
    s["시험 좋아진 비율"] = x.groupby("조건").apply(lambda g: (g.시험_샤프차 > 0).mean() * 100)
    s["둘 다 좋아진 비율"] = x.groupby("조건").apply(lambda g: ((g.학습_샤프차 > 0) & (g.시험_샤프차 > 0)).mean() * 100)
    s.index = [MOD_KO[i] for i in s.index]
    print(s.round(2).to_string())
    print("\n===== 시장별 평균 샤프 변화 (학습 / 시험) =====")
    print(x.groupby(["시장", "조건"])[["학습_샤프차", "시험_샤프차"]].mean().unstack().round(2).to_string())


if __name__ == "__main__":
    main()
