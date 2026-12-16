"""노란 추세선 + 이동평균선 숏 — 선물 일봉 25년 (나스닥·금·크루드) + 1시간봉 2년.
숏 진입: 주요 상승 추세선(연노랑) 아래로 종가 마감 (닿음 2+/3+) · 거름망: 없음 / 120선 아래+하락 / 200선 아래+하락 / 50<120 / 20<60<120 역배열
청산: 노란 하락선 위로 돌파 · 20선 위 · 50선 위 · 120선 위 마감 — 손절 1.5ATR · 비용 1틱+수수료."""
from __future__ import annotations
import itertools, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import futures_engine.engine as E
from research_1m_strategies import sim
from research_major_tl_lowtf import arrays, load as load_low, mirror_arrays
TS = lambda s: int(pd.Timestamp(s, tz="UTC").timestamp())  # noqa: E731
def sh(a, k=1): return np.r_[np.full(k, np.nan), a[:-k]]
CFG = {"일봉": dict(k=5, L=250, eras=[("2001~12", 0, TS("2013-01-01")), ("2013~19", TS("2013-01-01"), TS("2020-01-01")), ("2020~", TS("2020-01-01"), 10**12)]),
       "1시간봉": dict(k=12, L=480, eras=[("앞", 0, TS("2025-12-01")), ("뒤", TS("2025-12-01"), 10**12)])}
rows = []
for tf, cf in CFG.items():
    for spec in E.FUTURES:
        d = E.yahoo_history(spec["symbol"], "max", "1d").iloc[:-1].reset_index(drop=True) if tf == "일봉" else load_low(spec, "1시간봉")
        A = arrays(d); M = mirror_arrays(A)
        h, l, c, atr = A["h"], A["l"], A["c"], A["atr"]
        dv, dt, _, _ = E.major_down_line(h, c, atr, cf["k"], cf["L"])
        K = 2 * float(np.nanmax(h)); uv, ut, _, _ = E.major_down_line(K - l, K - c, atr, cf["k"], cf["L"]); uv = K - uv
        pc = sh(c); ma = {w: pd.Series(c).rolling(w, min_periods=w).mean().to_numpy() for w in (20, 50, 60, 120, 200)}
        with np.errstate(invalid="ignore"):
            ent = (c < uv) & (pc >= sh(uv))
            F = {"없음": np.ones(len(c), bool), "120선 아래+하락": (c < ma[120]) & (ma[120] < sh(ma[120], 10)), "200선 아래+하락": (c < ma[200]) & (ma[200] < sh(ma[200], 10)),
                 "50<120": ma[50] < ma[120], "20<60<120 역배열": (ma[20] < ma[60]) & (ma[60] < ma[120])}
            X = {"노란 하락선 돌파": (c > dv) & (pc <= sh(dv)), "20선 위": c > ma[20], "50선 위": c > ma[50], "120선 위": c > ma[120]}
        nz = lambda x: np.nan_to_num(np.asarray(x, float)).astype(bool)  # noqa: E731
        cost = dict(tick=spec["tick"], comm_pts=spec["comm_micro"] / spec["micro_tick_value"] * spec["tick"])
        for mt, (fn, fm), (xn, xm) in itertools.product((2, 3), F.items(), X.items()):
            tr = sim(M, nz(ent) & (ut >= mt) & nz(fm), 1.5 * M["atr"], None, nz(xm), 10**6, None, cost)
            t = np.array([x[0] for x in tr]); r = np.array([x[1] for x in tr])
            rec = dict(봉=tf, 종목=spec["code"], 닿음=f"{mt}+", 거름망=fn, 청산=xn, 거래=len(r), R=r.sum())
            for nm, a, b in cf["eras"]:
                m = (t >= a) & (t < b) if len(t) else np.array([], bool); rec[nm] = r[m].sum() if len(r) else 0.0
            rows.append(rec)
        print(tf, spec["code"], "완료", flush=True)
D = pd.DataFrame(rows); D.to_csv(ROOT / "research_out" / "tl_short_daily.csv", index=False)
pd.set_option("display.width", 260); pd.set_option("display.max_rows", 200)
for tf, cf in CFG.items():
    en = [e[0] for e in cf["eras"]]; g = D[D.봉 == tf]
    a = g.groupby(["닿음", "거름망", "청산"]).agg(거래=("거래", "sum"), R=("R", "sum"), 플러스종목=("R", lambda x: int((x > 0).sum())), **{e: (e, "sum") for e in en}).reset_index()
    a["평균R"] = a.R / a.거래.replace(0, np.nan); a["통과"] = (a[en] > 0).all(axis=1) & (a.플러스종목 == 3) & (a.거래 >= 20)
    print(f"\n######## {tf} 노란 선 숏 (3종목 합) — 조합 {len(a)}개 · 통과 {int(a.통과.sum())}개 · 전체 1회 평균 {a.R.sum() / a.거래.sum():+.3f}R · 플러스 조합 {(a.R > 0).mean() * 100:.0f}% ########")
    print(a.sort_values("R", ascending=False).head(12).round(2).to_string(index=False))
    print("  거름망별 1회 평균: " + " · ".join(f"{k} {v:+.2f}R" for k, v in a.groupby("거름망").apply(lambda x: x.R.sum() / max(x.거래.sum(), 1)).items()))
    print("  종목별 R 합 (모든 조합): " + " · ".join(f"{k} {v:+.0f}R" for k, v in g.groupby("종목").R.sum().items()))
