"""주요 추세선 돌파(5분봉) — 코인 5종목 2023-01~2026-11 (상승장·하락장 모두)로 방향 편향 확인. 비용 한쪽 0.04%.
선물 5분봉 3개월(하락장)에서 좋았던 '상승 추세선 이탈 숏 · 반대선 이탈 청산'이 상승장에서도 되는지, 롱은 상승장에서 되는지."""
from __future__ import annotations
import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from research_1m_strategies import load_coin, sim
from research_5m_search import to5
from research_major_tl_lowtf import arrays, line_signals, mirror_arrays
TS = lambda s: int(pd.Timestamp(s, tz="UTC").timestamp())  # noqa: E731
YEARS = [("2023", TS("2023-01-01"), TS("2024-01-01")), ("2024", TS("2024-01-01"), TS("2025-01-01")), ("2025", TS("2025-01-01"), TS("2026-01-01")), ("2026", TS("2026-01-01"), TS("2027-01-01"))]
rows = []
for sym in ("BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "BNBUSDT"):
    d = to5(load_coin(sym))
    A = arrays(d); M = mirror_arrays(A)
    up, dn, dt, ut = line_signals(A, 6, 288)
    px = {y: (d.close[(d.ts_utc >= a) & (d.ts_utc < b)].iloc[-1] / d.close[(d.ts_utc >= a) & (d.ts_utc < b)].iloc[0] - 1) * 100 for y, a, b in YEARS}
    for side, X, entry, opp, touch in (("롱", A, up, dn, dt), ("숏", M, dn, up, ut)):
        for mt in (2, 3):
            for exn in ("반대선 이탈", "시간 60봉"):
                tr = sim(X, entry & (touch >= mt), 1.5 * X["atr"], None, opp if exn == "반대선 이탈" else None, 60 if exn == "시간 60봉" else 10**6, None, dict(frac=0.0004))
                t = np.array([x[0] for x in tr]); r = np.array([x[1] for x in tr])
                rec = dict(종목=sym[:3], 방향=side, 닿음=f"{mt}+", 청산=exn, 거래=len(r), 평균R=r.mean())
                for y, a, b in YEARS:
                    m = (t >= a) & (t < b)
                    rec[f"{y}_R"] = r[m].sum(); rec[f"{y}_가격"] = px[y]
                rows.append(rec)
    print(sym, "완료", flush=True)
D = pd.DataFrame(rows); D.to_csv(ROOT / "research_out" / "major_tl_coin5m.csv", index=False)
pd.set_option("display.width", 250)
print("\n해마다 가격 변화(%):"); print(D.groupby("종목")[[f"{y}_가격" for y, _, _ in YEARS]].first().round(0).to_string())
a = D.groupby(["방향", "닿음", "청산"])[["거래"] + [f"{y}_R" for y, _, _ in YEARS]].sum()
a["평균R"] = D.groupby(["방향", "닿음", "청산"]).apply(lambda g: (g.평균R * g.거래).sum() / g.거래.sum())
print("\n5종목 합 R (해마다):"); print(a.round(1).to_string())
print("\n종목별 (숏 3+ 반대선 이탈):"); print(D[(D.방향 == "숏") & (D.닿음 == "3+") & (D.청산 == "반대선 이탈")][["종목", "거래"] + [f"{y}_R" for y, _, _ in YEARS]].round(1).to_string(index=False))
