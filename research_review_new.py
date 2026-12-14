"""종합 점검(최신 자료) + 새 전략 제안·검증 — 주식·코인 순환 포트폴리오 (일봉).

A. 지금 후보들(현재·이전·E 사다리·A 기울기·C 정배열) 다시 비교: 학습(2020-03~2024-11) / 시험(2024-12~) / 최근 3개월
B. 새 전략
   B1 빠른 재진입 지수 필터: 지수 필터 TL → TLF(TL 또는 지수 20선 위·상승·50선 위) / MA50 / MA200 / 필터 없음
   B2 규칙 섞기: 현재·E·A·C 네 규칙에 자금을 똑같이 나눠 운용 (규칙 하나에 운을 걸지 않음)
   B3 변동성 맞추기: 최근 20일 변동성이 평소보다 크면 투자 비중을 줄임 (빚내서 늘리지는 않음)
   B4 시장 간 배분: 4개 시장 규칙을 함께 운용 — 똑같이 / 최근 60일 성적 좋은 2개 시장에 (매달 조정)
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

START, SPLIT, END = "2020-03-01", "2024-12-01", "2026-12-31"
RECENT = "2026-09-01"


def seg_stats(r: pd.Series, ppy: int) -> dict:
    out = {}
    for name, mask in (("학습", r.index < SPLIT), ("시험", r.index >= SPLIT), ("최근3개월", r.index >= RECENT), ("전체", np.ones(len(r), bool))):
        x = r[mask].to_numpy()
        out[name] = stats(x, ppy) if len(x) > 5 else dict(cagr=np.nan, mdd=np.nan, sharpe=np.nan, ret=np.nan)
    return out


def line(name: str, st: dict) -> str:
    a, b, c, f = st["학습"], st["시험"], st["최근3개월"], st["전체"]
    return (f"  {name:34s} 학습 연{a['cagr']:+6.1f}% 낙폭{a['mdd']:5.0f}% 샤프{a['sharpe']:5.2f} | 시험 연{b['cagr']:+6.1f}% 낙폭{b['mdd']:5.0f}% 샤프{b['sharpe']:5.2f} | "
            f"최근3개월 {c['ret']:+6.1f}% | 전체 연{f['cagr']:+6.1f}% 낙폭{f['mdd']:5.0f}%")


def main() -> None:
    lab = Lab()
    series: dict[str, dict[str, pd.Series]] = {}
    for m, spec in ROTATION_RULES.items():
        p = lab.panel(m, START, END)
        cal = pd.to_datetime(p["cal"]).strftime("%Y-%m-%d")
        k, cost, ppy = spec["slots"], COST[m], p["ppy"]
        S = {"단순보유": pd.Series(bnh(p, cost), index=cal)}
        print(f"\n################ {m} (~{cal[-1]}) ################")
        print("[A] 지금 후보들")
        print(line("단순보유", seg_stats(S["단순보유"], ppy)))
        for cid, c in ROTATION_CANDIDATES.items():
            if c.get("mix"):
                continue
            r = pd.Series(simulate(p, Cfg.parse(c["rules"][m]), k, cost)["r"], index=cal)
            S[c["label"]] = r
            print(line(f"{c['label']} ({c['rules'][m]})", seg_stats(r, ppy)))
        cur = Cfg.parse(spec["rule"])
        print("[B1] 빠른 재진입 지수 필터 (현재 규칙의 매수·매도 그대로, 필터만 바꿈)")
        for reg, d in (("RGX", "TL"), ("RGX", "TLF"), ("RGX", "MA50"), ("RGX", "MA200"), ("RG", "TLF"), ("--", "MA200")):
            cfg = Cfg(cur.entry, cur.exit, reg, d)
            r = pd.Series(simulate(p, cfg, k, cost)["r"], index=cal)
            S[f"필터 {reg}@{d}"] = r
            tag = " ← 지금" if (reg == cur.regime and d == cur.regime_def) else ""
            print(line(f"필터 {'없음' if reg == '--' else reg + '@' + d}{tag}", seg_stats(r, ppy)))
        print("[B2] 규칙 섞기 (현재·E·A·C 똑같이)")
        mix = pd.concat([S[c["label"]] for cid, c in ROTATION_CANDIDATES.items() if cid in ("CURRENT", "LADDER", "SLOPE", "ORDER")], axis=1).mean(axis=1)
        S["규칙 섞기"] = mix
        print(line("규칙 섞기 4개", seg_stats(mix, ppy)))
        print("[B3] 변동성 맞추기 (현재 규칙)")
        base = S["현재 규칙"]
        vol = base.rolling(20, min_periods=10).std().shift(1)
        target = base[base.index < SPLIT].std()          # 학습 기간 평소 변동성 (미래 정보 없음)
        w = (target / vol).clip(upper=1.0).fillna(1.0)
        S["변동성 맞추기"] = base * w
        print(line("변동성 맞추기 (평소 이상이면 줄임)", seg_stats(base * w, ppy)))
        series[m] = S
    # [B4] 시장 간 배분
    print("\n################ [B4] 시장 간 배분 (4개 시장 현재 규칙) ################")
    idx = sorted(set().union(*[s["현재 규칙"].index for s in series.values()]))
    R = pd.DataFrame({m: s["현재 규칙"].reindex(idx).fillna(0.0) for m, s in series.items()})
    BH = pd.DataFrame({m: s["단순보유"].reindex(idx).fillna(0.0) for m, s in series.items()})
    MIX = pd.DataFrame({m: s["규칙 섞기"].reindex(idx).fillna(0.0) for m, s in series.items()})
    TLF = pd.DataFrame({m: s["필터 RGX@TLF"].reindex(idx).fillna(0.0) for m, s in series.items()})
    R.index = BH.index = MIX.index = TLF.index = pd.Index(idx)
    print(line("4시장 단순보유 (똑같이)", seg_stats(BH.mean(axis=1), 252)))
    print(line("4시장 현재 규칙 (똑같이)", seg_stats(R.mean(axis=1), 252)))
    print(line("4시장 규칙 섞기 (똑같이)", seg_stats(MIX.mean(axis=1), 252)))
    print(line("4시장 빠른 재진입 필터 (똑같이)", seg_stats(TLF.mean(axis=1), 252)))
    print(line("한국·미국만 현재 규칙 (똑같이)", seg_stats(R[["KOSPI", "KOSDAQ", "US"]].mean(axis=1), 252)))
    # 최근 60일 성적 상위 2개 시장 (매달 첫날 재조정, 판단은 전날까지 자료)
    eq = (1 + R).cumprod()
    mom = eq / eq.shift(60) - 1
    months = pd.Series(pd.to_datetime(R.index).to_period("M"), index=R.index)
    w = pd.DataFrame(0.0, index=R.index, columns=R.columns)
    cur_w = pd.Series(0.25, index=R.columns)
    for i, d in enumerate(R.index):
        if i > 0 and months.iloc[i] != months.iloc[i - 1]:
            mm = mom.iloc[i - 1].dropna()
            top = mm.sort_values(ascending=False).head(2)
            cur_w = pd.Series(0.0, index=R.columns)
            cur_w[top.index] = 0.5
        w.loc[d] = cur_w
    print(line("최근 60일 성적 상위 2개 시장에 반반", seg_stats((R * w).sum(axis=1), 252)))
    corr = R[R.index >= "2022-01-01"].replace(0, np.nan).corr().round(2)
    print("\n  시장끼리 일간 수익 상관 (2022~, 현재 규칙):\n" + corr.to_string())
    pd.to_pickle(series, ROOT / "research_out" / "review_series.pkl")


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    main()
