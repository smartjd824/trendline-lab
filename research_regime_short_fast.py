"""숏 흐름 판정을 더 빠른 이동평균선으로 — 120일선 중심 (+ 60·100·200 비교). 선물 일봉 25년 (나스닥·금·크루드).
① 판정 뒤 20일 수익률(연율) ② 하락일 때 숏 보유 ③ 20일 최저가 이탈 숏 + 하락 판정 (50일선 위 되사기 / 20일선 위 되사기, 손절 1.5ATR)."""
from __future__ import annotations
import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import futures_engine.engine as E
from research_regime_ls import ERAS, TFD, stats
from research_short_grid import entries as sg_entries, features as sgf, sim_short

def dn_regimes(c):
    ma = {w: c.rolling(w).mean() for w in (20, 50, 60, 100, 120, 200)}
    sl = lambda w, k=10: ma[w] - ma[w].shift(k)  # noqa: E731
    R = {}
    for w in (60, 100, 120, 200):
        R[f"{w}선 아래"] = c < ma[w]
        R[f"{w}선 아래+하락"] = (c < ma[w]) & (sl(w) < 0)
    R["50선<120선"] = ma[50] < ma[120]
    R["20<60<120 역배열"] = (ma[20] < ma[60]) & (ma[60] < ma[120])
    R["50선<200선"] = ma[50] < ma[200]
    valid = ma[200].notna()
    return {k: (v & valid).shift(1).fillna(False).astype(bool) for k, v in R.items()}

rowsA, rowsB, rowsC = [], [], []
for spec in E.FUTURES:
    df = E.yahoo_history(spec["symbol"], "max", "1d").iloc[:-1].reset_index(drop=True)
    idx = pd.to_datetime(df["ts_utc"], unit="s").dt.normalize()
    c = pd.Series(df["close"].to_numpy(float), index=idx); r1 = c.pct_change().fillna(0); f20 = c.shift(-20) / c - 1
    Fs = sgf(df, TFD); S_sig = sg_entries(Fs, TFD)["BRK20"]
    for rn, dn in dn_regimes(c).items():
        pos = -dn.astype(float); sr = pos * r1 - pos.diff().abs().fillna(0) * 0.0005
        recA = dict(종목=spec["code"], 판정=rn); recB = dict(종목=spec["code"], 판정=rn)
        for nm, a, b in ERAS:
            m = (c.index >= a) & (c.index < b)
            f = f20[m & dn.to_numpy()].dropna()
            recA[nm] = ((1 + f.mean()) ** (252 / 20) - 1) * 100 if len(f) > 20 else np.nan
            recA[nm + "_비율"] = (m & dn.to_numpy()).sum() / m.sum() * 100
            recB[nm] = stats(sr[m])[0]
        rowsA.append(recA); rowsB.append(recB)
        dnm = dn.reindex(idx).to_numpy()
        for ex in ("S50", "S20"):
            tr = sim_short(Fs, S_sig & dnm, ex, spec, TFD)
            t = np.array([x["t"] for x in tr]); r = np.array([x["r"] for x in tr])
            rec = dict(종목=spec["code"], 판정=rn, 청산="50선 위" if ex == "S50" else "20선 위", 거래=len(r), R=r.sum())
            for nm, a, b in ERAS:
                mm = (t >= pd.Timestamp(a).timestamp()) & (t < pd.Timestamp(b).timestamp()) if len(t) else np.array([], bool)
                rec[nm] = r[mm].sum() if len(r) else 0.0
            rowsC.append(rec)
    print(spec["code"], "완료", flush=True)
A, B, C = pd.DataFrame(rowsA), pd.DataFrame(rowsB), pd.DataFrame(rowsC)
en = [e[0] for e in ERAS]
pd.set_option("display.width", 260); pd.set_option("display.max_rows", 200)
order = ["60선 아래", "60선 아래+하락", "100선 아래", "100선 아래+하락", "120선 아래", "120선 아래+하락", "50선<120선", "20<60<120 역배열", "200선 아래", "200선 아래+하락", "50선<200선"]
print("\n① '하락' 판정 뒤 20일 수익률 (연율 %) — 마이너스여야 숏이 맞음")
pa = A.set_index(["판정", "종목"])[en].unstack("종목").reindex(order).round(0)
print(pa.to_string())
neg = A.assign(n=(A[en] < 0).sum(axis=1)).pivot_table(index="판정", columns="종목", values="n").reindex(order)
print("\n   마이너스였던 시대 수 (3시대 중):"); print(neg.to_string())
print("\n② 하락일 때만 숏 보유 — 연복리 %")
print(B.set_index(["판정", "종목"])[en].unstack("종목").reindex(order).round(1).to_string())
print("\n③ 20일 최저가 이탈 숏 + 하락 판정 — 3종목 합 R")
s = C.groupby(["판정", "청산"])[["거래", "R"] + en].sum().reindex(order, level=0)
s["3시대 모두+"] = (s[en] > 0).all(axis=1)
print(s.round(1).to_string())
print("\n   종목별 (50선 위 되사기):")
print(C[C.청산 == "50선 위"].pivot_table(index="판정", columns="종목", values="R").reindex(order).round(1).to_string())
