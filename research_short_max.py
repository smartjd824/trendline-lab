"""숏(매도 진입) 최대 기간 검증 — 일봉 2000년~ (야후 연속월물 전체, 약 26년).

1시간봉은 야후가 최근 약 2년만 줘서 이것이 최대 (research_short_grid.py).
일봉 전체 기간에 research_short_grid의 진입 9 × 필터 4 × 청산 7 조합을 모두 적용.
시대 셋으로 나눔: A 2000~2009 (닷컴 붕괴·금융위기) / B 2010~2019 / C 2020~ (코로나·2022 약세장)
→ 세 시대 모두 플러스인 조합만 '믿을 만함'. 연도별 성적·종목 3개 모두 플러스인지도 확인.
(일봉은 월물 교체 보정 없음 — 크루드는 교체 차이가 커서 조심)
"""
from __future__ import annotations
import itertools, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import futures_engine.engine as E  # noqa: E402
from research_short_grid import EXITS, FILTERS, entries, features, filters, sim_short  # noqa: E402

TF = dict(brk=(20, 55), long=200, month=21, time=10, warm=250)
ERAS = [("A 2000~09", "2000-01-01", "2010-01-01"), ("B 2010~19", "2010-01-01", "2020-01-01"), ("C 2020~", "2020-01-01", "2100-01-01")]


def era_of(ts: np.ndarray) -> np.ndarray:
    out = np.full(len(ts), "", dtype=object)
    for name, a, b in ERAS:
        m = (ts >= pd.Timestamp(a, tz="UTC").timestamp()) & (ts < pd.Timestamp(b, tz="UTC").timestamp())
        out[m] = name
    return out


def main():
    pd.set_option("display.width", 260); pd.set_option("display.max_rows", 400)
    rows, yearly = [], []
    for spec in E.FUTURES:
        d = E.yahoo_history(spec["symbol"], "max", "1d").iloc[:-1].reset_index(drop=True)
        F = features(d, TF)
        EN, FI = entries(F, TF), filters(F, TF)
        first = pd.to_datetime(F["t"][TF["warm"]], unit="s").date()
        print(f"{spec['code']} {len(d)}봉 · 검증 시작 {first} · 가격 {F['close'][TF['warm']]:,.1f} → {F['close'][-1]:,.1f}", flush=True)
        for (en, s), (fn, f), ex in itertools.product(EN.items(), FI.items(), EXITS):
            tr = sim_short(F, s & f, ex, spec, TF)
            r = np.array([x["r"] for x in tr]); t = np.array([x["t"] for x in tr], dtype=np.int64)
            er = era_of(t) if len(t) else np.array([], dtype=object)
            cum = np.cumsum(r) if len(r) else np.zeros(1)
            rec = dict(종목=spec["code"], 진입=en, 필터=fn, 청산=ex, 거래=len(r), 승률=(r > 0).mean() * 100 if len(r) else np.nan,
                       평균R=r.mean() if len(r) else np.nan, R합=r.sum(), 최대손실R=float(np.max(np.maximum.accumulate(np.r_[0, cum]) - np.r_[0, cum])))
            for name, _, _ in ERAS:
                m = er == name
                rec[f"{name[0]}거래"] = int(m.sum()); rec[f"{name[0]}R"] = r[m].sum() if m.any() else 0.0
            if len(r):
                ys = pd.Series(r, index=pd.to_datetime(t, unit="s").year).groupby(level=0).sum()
                rec["플러스해"], rec["마이너스해"] = int((ys > 0).sum()), int((ys < 0).sum())
                for y, v in ys.items():
                    yearly.append(dict(종목=spec["code"], 진입=en, 필터=fn, 청산=ex, 해=y, R=v))
            rows.append(rec)
    D = pd.DataFrame(rows); Y = pd.DataFrame(yearly)
    D.to_csv(ROOT / "research_out" / "short_max.csv", index=False)
    Y.to_csv(ROOT / "research_out" / "short_max_yearly.csv", index=False)
    D["세시대플러스"] = (D.AR > 0) & (D.BR > 0) & (D.CR > 0) & (D.A거래 >= 3) & (D.B거래 >= 3) & (D.C거래 >= 3)
    print("\n===== 종목별: 세 시대 모두 플러스인 조합 수 / 전체 =====")
    for c in D.종목.unique():
        g = D[D.종목 == c]
        print(f"  {c}: {int(g.세시대플러스.sum())}/{len(g)} · 전체 R합>0 비율 {(g.R합 > 0).mean() * 100:.0f}%")
    cols = ["종목", "진입", "필터", "청산", "거래", "승률", "평균R", "R합", "최대손실R", "A거래", "AR", "B거래", "BR", "C거래", "CR", "플러스해", "마이너스해"]
    print("\n===== 세 시대 모두 플러스 (평균R 순) =====")
    print(D[D.세시대플러스].sort_values("평균R", ascending=False)[cols].round(2).to_string(index=False))
    agg = D.groupby(["진입", "필터", "청산"]).agg(R합=("R합", "sum"), 거래=("거래", "sum"), 플러스종목=("R합", lambda x: int((x > 0).sum())),
                                              세시대종목=("세시대플러스", "sum")).reset_index()
    agg["평균R"] = agg.R합 / agg.거래.replace(0, np.nan)
    print("\n===== 3종목 모두 전체 플러스인 조합 (같은 규칙이 종목 가리지 않고 통하는지) =====")
    print(agg[agg.플러스종목 == 3].sort_values("평균R", ascending=False).round(2).to_string(index=False))
    for key in ("진입", "필터", "청산"):
        s = D.groupby(["종목", key])["R합"].mean().unstack(0).round(1)
        print(f"\n  ▶ {key}별 평균 R합 (종목별)\n" + s.to_string())


if __name__ == "__main__":
    main()
