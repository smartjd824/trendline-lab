"""최근 2년을 '안 본 미래'로 떼어 두고 골든크로스 규칙 평가 (승률 포함).

학습 2020-03-01 ~ 2024-11-30 으로 규칙 선택 → 시험 2024-12-01 ~ 2026-11-30 성적 확인.
승률·1회 평균 수익: 순환 포트폴리오의 실제 매수→매도 기록으로 계산 (기간 끝 보유분은 마지막 종가로 평가).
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

TRAIN = ("2020-03-01", "2024-11-30")
TEST = ("2024-12-01", "2026-11-30")
GC_WORDS = ("GCI", "GC40")


def trade_stats(p: dict, cfg: Cfg, k: int, cost: float) -> dict:
    sim = simulate(p, cfg, k, cost, return_state=True, liquidate_end=True)
    log = sim["state"]["log"]
    C = pd.DataFrame(p["F"].c).ffill().to_numpy()
    open_buy: dict[int, float] = {}
    rets = []
    for t, j, side, px in log:
        if side == "BUY":
            open_buy[j] = px
        elif j in open_buy:
            rets.append(px / open_buy.pop(j) * (1 - cost) ** 2 - 1)
    for j, px in open_buy.items():   # 기간 끝까지 들고 있던 것
        rets.append(C[-1, j] / px * (1 - cost) ** 2 - 1)
    st = stats(sim["r"], p["ppy"])
    r = np.array(rets) if rets else np.array([np.nan])
    st.update(n=len(rets), win=float(np.nanmean(r > 0) * 100) if rets else np.nan,
              avg=float(np.nanmean(r) * 100), med=float(np.nanmedian(r) * 100), expo=sim["expo"])
    return st


def main() -> None:
    lab = Lab()
    pd.set_option("display.width", 260)
    summary = []
    for m, spec in ROTATION_RULES.items():
        cur = Cfg.parse(spec["rule"])
        k, cost = spec["slots"], COST[m]
        entries = [cur.entry, "SLOPE", "ORD5_20_40", "GCI", "GC40", "GCI+SLOPE", "GC40+SLOPE",
                   f"GCI+{cur.entry}", f"GC40+{cur.entry}", "GCI+GC40"]
        exits = list(dict.fromkeys([cur.exit, "SLP2", "S20N", "MA20x3", "MA50x2", "SLOW"]))
        cfgs = [Cfg(e, x, r, d) for e, x, (r, d) in itertools.product(entries, exits, [("RGX", "TL"), ("RG", "TL")])]
        ptr, pte = lab.panel(m, *TRAIN), lab.panel(m, *TEST)
        rows = []
        for cfg in cfgs:
            a = stats(simulate(ptr, cfg, k, cost)["r"], ptr["ppy"])
            rows.append(dict(cfg=cfg, gc=any(w in cfg.entry for w in GC_WORDS), tr_sh=a["sharpe"], tr_cagr=a["cagr"], tr_mdd=a["mdd"]))
        R = pd.DataFrame(rows)
        best_gc = R[R.gc].sort_values("tr_sh", ascending=False).iloc[0]["cfg"]
        best_non = R[~R.gc].sort_values("tr_sh", ascending=False).iloc[0]["cfg"]
        picks = [("지금 규칙", cur), ("학습 1위 골든크로스", best_gc), ("학습 1위 골든크로스 아님", best_non)]
        print(f"\n================ {m} (칸 {k}) ================")
        bt, be = stats(bnh(ptr, cost), ptr["ppy"]), stats(bnh(pte, cost), pte["ppy"])
        print(f"  {'단순보유':28s} 학습 연{bt['cagr']:+6.1f}% 낙폭{bt['mdd']:6.0f}% 샤프{bt['sharpe']:5.2f} || 시험 연{be['cagr']:+6.1f}% 낙폭{be['mdd']:6.0f}% 샤프{be['sharpe']:5.2f}")
        for name, cfg in picks:
            a = trade_stats(ptr, cfg, k, cost)
            b = trade_stats(pte, cfg, k, cost)
            print(f"  {name:16s} {cfg.label():36s}\n"
                  f"     학습: 연{a['cagr']:+6.1f}% 낙폭{a['mdd']:6.0f}% 샤프{a['sharpe']:5.2f} · {a['n']:4d}회 승률{a['win']:4.0f}% 1회평균{a['avg']:+5.1f}% 중앙{a['med']:+5.1f}%\n"
                  f"     시험: 연{b['cagr']:+6.1f}% 낙폭{b['mdd']:6.0f}% 샤프{b['sharpe']:5.2f} · {b['n']:4d}회 승률{b['win']:4.0f}% 1회평균{b['avg']:+5.1f}% 중앙{b['med']:+5.1f}% · 투자비중 {b['expo']:.0f}%")
            summary.append(dict(시장=m, 구분=name, 규칙=cfg.label(), 학습샤프=a["sharpe"], 시험연복리=b["cagr"], 시험낙폭=b["mdd"],
                                시험샤프=b["sharpe"], 시험승률=b["win"], 시험1회=b["avg"], 단순보유시험연복리=be["cagr"]))
        # 전체 100개: 골든크로스 계열 vs 나머지 — 시험 기간 성적 분포
        te = [stats(simulate(pte, c, k, cost)["r"], pte["ppy"])["sharpe"] for c in R["cfg"]]
        R["te_sh"] = te
        cur_te = R[R.cfg == cur]["te_sh"].iloc[0]
        for flag, label in ((True, "골든크로스 계열"), (False, "그 밖의 규칙")):
            g = R[R.gc == flag]
            print(f"  [{label} {len(g)}개] 시험 샤프 중앙 {g.te_sh.median():.2f} · 지금 규칙({cur_te:.2f})보다 나은 비율 {(g.te_sh > cur_te).mean() * 100:.0f}% · "
                  f"학습-시험 순위 상관 {g[['tr_sh', 'te_sh']].corr(method='spearman').iloc[0, 1]:+.2f}")
    out = ROOT / "research_out"
    out.mkdir(exist_ok=True)
    pd.DataFrame(summary).to_csv(out / "rotation_holdout.csv", index=False)


if __name__ == "__main__":
    main()
