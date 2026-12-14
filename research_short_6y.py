"""숏 후보 6년 검증 (일봉 2020-12 ~ 2026-12) — 연도별로 나눠서 매년 꾸준한지 확인.

1시간봉은 야후가 최근 약 2년만 줘서 6년 검증 불가 → 일봉으로:
  ① 크루드 '200일선 하락 중 200일선 하향 돌파' 숏 (청산 50일선 / 사다리 10-30-60 / 사다리 30-100-250)
  ② 금 1시간봉 규칙(200선 아래·하락 중 20↘40 데드크로스, 빠른 청산)을 일봉으로 옮긴 형태
     - 같은 숫자(일봉 20/40/200) · 짧게 줄인 숫자(일봉 5↘10, 기준 50일선 아래·하락)
  ③ 같은 규칙을 3종목 모두에 (한 종목에만 맞는지 확인)
앞 4년(2020-12~2024-11)으로 보고 뒤 2년(2024-12~)으로 확인. 성과 R = 1.5ATR 위험 1개 단위, 달러 = 마이크로 1계약.
"""
from __future__ import annotations
import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import futures_engine.engine as E  # noqa: E402
from research_short_grid import features, prev, sim_short  # noqa: E402

START, SPLIT = pd.Timestamp("2020-12-01", tz="UTC").timestamp(), pd.Timestamp("2024-12-01", tz="UTC").timestamp()
TF = dict(brk=(20, 55), long=200, month=21, time=10, warm=250)


def rules(F):
    c = F["close"]
    out = {}
    def down(w, k=10):
        m = F[w]; return (c < m) & (m < prev(m, k))
    def cross_dn(a, b):
        return (prev(a) >= prev(b)) & (a < b)
    out["200일선 하향 돌파 (200일선 하락 중)"] = cross_dn(c, F[200]) & (F[200] < prev(F[200], 10))
    out["데드크로스 20↘40 (200일선 아래·하락)"] = cross_dn(F[20], F[40]) & down(200)
    out["데드크로스 5↘10 (50일선 아래·하락)"] = cross_dn(F[5], F[10]) & down(50, 5)
    out["데드크로스 10↘20 (50일선 아래·하락)"] = cross_dn(F[10], F[20]) & down(50, 5)
    return {k: np.nan_to_num(v.astype(float)).astype(bool) for k, v in out.items()}


def main():
    pd.set_option("display.width", 260); pd.set_option("display.max_rows", 300)
    rows, yearly = [], []
    for spec in E.FUTURES:
        d = E.yahoo_history(spec["symbol"], "max", "1d")
        d = d[d["ts_utc"] >= pd.Timestamp("2019-06-01", tz="UTC").timestamp()].iloc[:-1].reset_index(drop=True)
        F = features(d, TF)
        F[10] = d["close"].rolling(10, min_periods=10).mean().to_numpy()
        px0 = F["close"][np.searchsorted(F["t"], START)]
        print(f"{spec['code']} 6년 가격 변화 {(F['close'][-1] / px0 - 1) * 100:+.0f}%", flush=True)
        for rn, s in rules(F).items():
            for ex in ("S20", "S50", "CH3", "T2R", "LADF", "LAD"):
                tr = [x for x in sim_short(F, s, ex, spec, TF) if x["t"] >= START]
                r = np.array([x["r"] for x in tr]); u = np.array([x["usd"] for x in tr]); t = np.array([x["t"] for x in tr], dtype=np.int64)
                b = t >= SPLIT
                cum = np.cumsum(r) if len(r) else np.zeros(1)
                yr = pd.to_datetime(t, unit="s").year if len(t) else []
                ys = pd.Series(r, index=yr).groupby(level=0).sum() if len(r) else pd.Series(dtype=float)
                rows.append(dict(종목=spec["code"], 규칙=rn, 청산=ex, 거래=len(r), 승률=(r > 0).mean() * 100 if len(r) else np.nan,
                                 평균R=r.mean() if len(r) else np.nan, R합=r.sum(), 최대손실R=float(np.max(np.maximum.accumulate(np.r_[0, cum]) - np.r_[0, cum])),
                                 앞거래=int((~b).sum()), 앞R=r[~b].sum(), 뒤거래=int(b.sum()), 뒤R=r[b].sum(), 달러=u.sum(),
                                 플러스해=int((ys > 0).sum()), 마이너스해=int((ys < 0).sum())))
                for y, v in ys.items():
                    yearly.append(dict(종목=spec["code"], 규칙=rn, 청산=ex, 해=y, R=v))
    D = pd.DataFrame(rows); Y = pd.DataFrame(yearly)
    D.to_csv(ROOT / "research_out" / "short_6y.csv", index=False)
    print("\n===== 6년 일봉 (2020-12~) 숏 결과 =====")
    print(D.round(2).to_string(index=False))
    print("\n===== 연도별 R (주요 후보) =====")
    for (c, rn, ex) in [("CL", "200일선 하향 돌파 (200일선 하락 중)", "S50"), ("CL", "200일선 하향 돌파 (200일선 하락 중)", "LADF"),
                        ("CL", "200일선 하향 돌파 (200일선 하락 중)", "LAD"), ("GC", "데드크로스 20↘40 (200일선 아래·하락)", "S20"),
                        ("GC", "데드크로스 5↘10 (50일선 아래·하락)", "S20"), ("GC", "데드크로스 5↘10 (50일선 아래·하락)", "CH3"),
                        ("GC", "데드크로스 10↘20 (50일선 아래·하락)", "S20")]:
        y = Y[(Y.종목 == c) & (Y.규칙 == rn) & (Y.청산 == ex)].set_index("해")["R"].round(1)
        print(f"  {c} {rn} / {ex}: " + " · ".join(f"{k} {v:+.1f}" for k, v in y.items()))


if __name__ == "__main__":
    main()
