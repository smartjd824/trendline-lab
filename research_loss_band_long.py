"""'약한 조정 때 매수 쉬기'를 더 긴 자료로 확인 (1시간봉 2년 연구 research_loss_features의 결과 검증).

규칙: 신호 날의 20일 수익률이 -4.5% ~ -1.2% (NBP) 이면 매수하지 않음 · 변동성 기준판 NBZ: 20일 수익률 ÷ (일간 변동성 × √20) 이 -0.9 ~ -0.25
A. 선물 일봉 25년 (2001~): 롱 조합 전부(진입 10 × 필터 2 × 청산 7) + 지금 전략의 일봉판 — 쉬기 전/후를 실제로 다시 시뮬레이션
   시대: 2001~09 · 2010~19 · 2020~
B. 주식·코인 순환 포트폴리오 (2020-03~): 후보 규칙 5개 × 4개 시장 — 학습 ~2024-11 / 시험 2024-12~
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

TF = dict(brk=(20, 55), long=200, month=21, time=10, warm=250)
ERAS = [("2001~09", 0, pd.Timestamp("2010-01-01", tz="UTC").timestamp()), ("2010~19", pd.Timestamp("2010-01-01", tz="UTC").timestamp(),
        pd.Timestamp("2020-01-01", tz="UTC").timestamp()), ("2020~", pd.Timestamp("2020-01-01", tz="UTC").timestamp(), 1e12)]
CUR = {("SLP", "200선↓", "S20"): "기울기형", ("DC_SET", "없음", "LAD"): "사다리", ("LOSE120", "없음", "LAD"): "120선 회복", ("BRK20", "없음", "S50"): "일봉 돌파"}


def bands(close: np.ndarray) -> dict[str, np.ndarray]:
    c = pd.Series(close)
    r20 = (c / c.shift(20) - 1) * 100
    vol = (c.pct_change() * 100).rolling(60, min_periods=20).std() * np.sqrt(20)
    z = r20 / vol
    return {"그대로": np.zeros(len(c), bool), "NBP": r20.between(-4.5, -1.2).to_numpy(), "NBZ": z.between(-0.9, -0.25).to_numpy()}


def part_a() -> pd.DataFrame:
    rows = []
    for spec in E.FUTURES:
        df = E.yahoo_history(spec["symbol"], "max", "1d").iloc[:-1].reset_index(drop=True)
        B = bands(df["close"].to_numpy(float))
        F = features(mirror(df).reset_index(drop=True), TF)
        EN, FI = entries(F, TF), filters(F, TF)
        for (en, s), fn, ex in itertools.product(EN.items(), ("없음", "200선↓"), EXITS):
            for bn, bm in B.items():
                tr = sim_short(F, s & FI[fn] & ~bm, ex, spec, TF)
                t = np.array([x["t"] for x in tr]); r = np.array([x["r"] for x in tr])
                rec = dict(종목=spec["code"], 진입=en, 필터=fn, 청산=ex, 규칙=bn, 거래=len(r), R=r.sum())
                for nm, a, b in ERAS:
                    m = (t >= a) & (t < b) if len(t) else np.array([], bool)
                    rec[nm] = r[m].sum() if m.any() else 0.0
                rows.append(rec)
        print("A", spec["code"], "완료", flush=True)
    return pd.DataFrame(rows)


def part_b() -> pd.DataFrame:
    from config import ROTATION_CANDIDATES, ROTATION_RULES
    from strategy_lab import Cfg, Lab, simulate, stats
    from backend.rotation import COST
    lab = Lab()
    rows = []
    for m, spec in ROTATION_RULES.items():
        p = lab.panel(m, "2020-03-01", "2026-12-31")
        tr = np.asarray(pd.to_datetime(p["cal"]) < "2024-12-01")
        k, cost, ppy = spec["slots"], COST[m], p["ppy"]
        done = set()
        for cid, c in ROTATION_CANDIDATES.items():
            if c.get("mix") or c["rules"][m] in done:
                continue
            done.add(c["rules"][m])
            for bn in ("그대로", "NBP", "NBZ"):
                rule = c["rules"][m]
                if bn != "그대로":
                    e, rest = rule.split("|", 1)
                    rule = f"{e}~{bn}|{rest}"
                r = simulate(p, Cfg.parse(rule), k, cost)["r"]
                a, b = stats(r[tr], ppy), stats(r[~tr], ppy)
                rows.append(dict(시장=m, 후보=c["label"], 규칙=bn, 학습_연=a["cagr"], 학습_샤프=a["sharpe"], 학습_낙폭=a["mdd"],
                                 시험_연=b["cagr"], 시험_샤프=b["sharpe"], 시험_낙폭=b["mdd"]))
        print("B", m, "완료", flush=True)
    return pd.DataFrame(rows)


def main() -> None:
    pd.set_option("display.width", 260); pd.set_option("display.max_rows", 300)
    A = part_a()
    A.to_csv(ROOT / "research_out" / "loss_band_futures_daily.csv", index=False)
    key = ["종목", "진입", "필터", "청산"]
    base = A[A.규칙 == "그대로"].set_index(key)
    print("\n################ A. 선물 일봉 25년 — 쉬기 전 대비 변화 ################")
    for bn in ("NBP", "NBZ"):
        x = A[A.규칙 == bn].set_index(key)
        d = x[["R"] + [e[0] for e in ERAS]] - base[["R"] + [e[0] for e in ERAS]]
        ok = base.거래 >= 10
        d = d[ok]
        print(f"\n▶ {'20일 수익률 -4.5~-1.2%' if bn == 'NBP' else '변동성 기준 -0.9~-0.25'} : 조합 {len(d)}개")
        print("   좋아진 조합 비율 — 전체 {:.0f}% · ".format((d.R > 0).mean() * 100)
              + " · ".join(f"{e[0]} {(d[e[0]] > 0).mean() * 100:.0f}%" for e in ERAS)
              + f" · 세 시대 모두 {((d[[e[0] for e in ERAS]] > 0).all(axis=1)).mean() * 100:.0f}%")
        print("   평균 변화 R — 전체 {:+.2f} · ".format(d.R.mean()) + " · ".join(f"{e[0]} {d[e[0]].mean():+.2f}" for e in ERAS))
        print("   종목별 좋아진 비율: " + " · ".join(f"{c} {(d.xs(c, level=0).R > 0).mean() * 100:.0f}%" for c in ("NQ", "GC", "CL")))
        print("   지금 전략 일봉판 (3종목 합 R: 그대로 → 쉬기)")
        for (en, fn, ex), nm in CUR.items():
            b0 = base.loc[[(c, en, fn, ex) for c in ("NQ", "GC", "CL")]]
            b1 = x.loc[[(c, en, fn, ex) for c in ("NQ", "GC", "CL")]]
            print(f"     {nm}: {b0.R.sum():+.1f} → {b1.R.sum():+.1f}R (거래 {int(b0.거래.sum())} → {int(b1.거래.sum())}) · "
                  + " · ".join(f"{e[0]} {b0[e[0]].sum():+.1f}→{b1[e[0]].sum():+.1f}" for e in ERAS))
    Bt = part_b()
    Bt.to_csv(ROOT / "research_out" / "loss_band_stocks.csv", index=False)
    print("\n################ B. 주식·코인 순환 포트폴리오 ################")
    print(Bt.round(2).to_string(index=False))
    base = Bt[Bt.규칙 == "그대로"].set_index(["시장", "후보"])
    for bn in ("NBP", "NBZ"):
        x = Bt[Bt.규칙 == bn].set_index(["시장", "후보"])
        d = x[["학습_샤프", "시험_샤프", "시험_연", "시험_낙폭"]] - base[["학습_샤프", "시험_샤프", "시험_연", "시험_낙폭"]]
        print(f"\n▶ {bn}: 학습 샤프 좋아진 비율 {(d.학습_샤프 > 0).mean() * 100:.0f}% · 시험 샤프 {(d.시험_샤프 > 0).mean() * 100:.0f}% · "
              f"둘 다 {((d.학습_샤프 > 0) & (d.시험_샤프 > 0)).mean() * 100:.0f}% · 평균 샤프 변화 학습 {d.학습_샤프.mean():+.2f} / 시험 {d.시험_샤프.mean():+.2f}")
        print(d.groupby(level=0).mean().round(2).to_string())


if __name__ == "__main__":
    main()
