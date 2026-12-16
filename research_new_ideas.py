"""새 아이디어 1·2·3 시험.

1. 눌림 반등(평균회귀): 종가 > 200일선 & 2일 RSI < 10 → 다음 날 시가 매수 · 종가 > 5일선이면 다음 날 시가 매도 (또는 10일 뒤) · 비상 손절 3ATR
   (a) 선물 일봉 25년 (나스닥·금·크루드) — 2001~12 / 2013~19 / 2020~ · 지금 일봉 돌파와 함께 운용할 때
   (b) 주식·코인 전 종목 종목별 매매 (비용 반영) — 2020~21 / 2022~23 / 2024~
2. 테마 모멘텀 순위 (주식·코인 순환, 현재 규칙): 테마 60일 수익률 순위 + 내 120일 수익률 순위 / 테마만
3. 전략 성적 따라 비중: 순환 포트폴리오 수익 곡선이 50일 평균 아래면 다음 날 비중 절반 (현재 규칙)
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
TS = lambda s: int(pd.Timestamp(s, tz="UTC").timestamp())  # noqa: E731


def mr_arrays(df: pd.DataFrame) -> dict:
    o, h, l, c = (df[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    cs = pd.Series(c)
    d = cs.diff()
    g = d.clip(lower=0).ewm(alpha=1 / 2, adjust=False, min_periods=2).mean()
    ls = (-d).clip(lower=0).ewm(alpha=1 / 2, adjust=False, min_periods=2).mean()
    rsi2 = (100 - 100 / (1 + g / ls.replace(0, np.nan))).fillna(100).to_numpy()
    pc = np.r_[np.nan, c[:-1]]
    tr = np.fmax(np.fmax(h - l, np.abs(h - pc)), np.abs(l - pc))
    atr = pd.Series(tr).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean().to_numpy()
    ma200, ma5 = cs.rolling(200, min_periods=200).mean().to_numpy(), cs.rolling(5, min_periods=5).mean().to_numpy()
    with np.errstate(invalid="ignore"):
        sig = np.nan_to_num((c > ma200) & (rsi2 < 10)).astype(bool)
        ex = np.nan_to_num(c > ma5).astype(bool)
    return dict(o=o, h=h, l=l, c=c, atr=atr, sig=sig, ex=ex, t=df["ts_utc"].to_numpy(np.int64))


def mr_sim(A: dict, tick: float = 0.0, cost_frac: float = 0.0, max_hold: int = 10, stop_mult: float = 3.0):
    o, l, c, atr = A["o"], A["l"], A["c"], A["atr"]
    n = len(c)
    out, nxt = [], 220
    for i in np.flatnonzero(A["sig"][:-1] & np.isfinite(atr[:-1])):
        if i < nxt:
            continue
        ei, ep, a = i + 1, o[i + 1], atr[i]
        stop = ep - stop_mult * a
        j, xp, st = ei, None, False
        while j < n:
            if j > ei and o[j] <= stop:
                xp, st = o[j], True; break
            if l[j] <= stop:
                xp, st = stop, True; break
            if (A["ex"][j] or j - ei + 1 >= max_hold) and j + 1 < n:
                xp = o[j + 1]; j += 1; break
            j += 1
        if xp is None:
            xp, j = c[-1], n - 1
        out.append((int(A["t"][ei]), int(A["t"][j]), (xp - ep - (2 + st) * tick - (ep + xp) * cost_frac) / (1.5 * a), (xp - ep - (2 + st) * tick) / tick if tick else np.nan))
        nxt = j
    return out


def part1a() -> None:
    import futures_engine.engine as E
    from research_tlma_search import build, sim
    print("\n################ 1(a) 눌림 반등 — 선물 일봉 25년 ################")
    eras = [("2001~12", 0, TS("2013-01-01")), ("2013~19", TS("2013-01-01"), TS("2020-01-01")), ("2020~", TS("2020-01-01"), 10**12)]
    comb = []
    for spec in E.FUTURES:
        df = E.yahoo_history(spec["symbol"], "max", "1d").iloc[:-1].reset_index(drop=True)
        A = mr_arrays(df)
        tr = mr_sim(A, spec["tick"])
        t = np.array([x[0] for x in tr]); r = np.array([x[2] for x in tr])
        D = build(df)
        bt, br = sim(D, D["T"]["HH20"], D["X"]["XM50"], 1.5, spec)
        line = " · ".join(f"{nm} {int(((t >= a) & (t < b)).sum())}회 {r[(t >= a) & (t < b)].sum():+.1f}R" for nm, a, b in eras)
        print(f"  {spec['code']} 눌림 반등: 25년 {len(r)}회 (1년 {len(r) / 25:.1f}번) 승률 {(r > 0).mean() * 100:.0f}% 1회 {r.mean():+.2f}R · {line}")
        # 함께 운용: 월별 R 합의 상관 · 합친 손익÷최대손실
        mr_m = pd.Series(r, index=pd.to_datetime([x[1] for x in tr], unit="s").to_period("M")).groupby(level=0).sum()
        bo_m = pd.Series(br, index=pd.to_datetime(bt, unit="s").to_period("M")).groupby(level=0).sum()
        both = pd.concat([mr_m, bo_m], axis=1).fillna(0)
        both.columns = ["반등", "돌파"]
        comb.append(both.assign(종목=spec["code"]))
        def ratio(x):
            cum = x.cumsum(); dd = (cum.cummax() - cum).max()
            return x.sum() / dd if dd > 0 else np.nan
        print(f"     월별 상관(반등 vs 일봉 돌파) {both.corr().iloc[0, 1]:+.2f} · 손익÷최대손실: 돌파만 {ratio(both.돌파):.1f} · 반등만 {ratio(both.반등):.1f} · 둘 다 {ratio(both.sum(axis=1)):.1f}")
    allc = pd.concat(comb).groupby(level=0)[["반등", "돌파"]].sum()
    cum = lambda x: (x.cumsum().cummax() - x.cumsum()).max()  # noqa: E731
    print(f"  3종목 합: 돌파만 R {allc.돌파.sum():+.1f} (최대손실 {cum(allc.돌파):.1f}) · 반등만 {allc.반등.sum():+.1f} ({cum(allc.반등):.1f}) · 둘 다 {allc.sum(axis=1).sum():+.1f} ({cum(allc.sum(axis=1)):.1f})")


def part1b() -> None:
    from config import ASSETS
    from strategy_lab import build_indicator_map
    from backend.rotation import COST
    mk = {a["symbol"]: a["market"] for a in ASSETS}
    ind = build_indicator_map()
    P = [("2020~21", TS("2020-03-01"), TS("2022-01-01")), ("2022~23", TS("2022-01-01"), TS("2024-01-01")), ("2024~", TS("2024-01-01"), 10**12)]
    res = {m: {p[0]: [] for p in P} for m in ("KOSPI", "KOSDAQ", "US", "CRYPTO")}
    for sym, d in ind.items():
        if sym not in mk or len(d) < 400:
            continue
        df = pd.DataFrame({"ts_utc": pd.to_datetime(d["date"]).to_numpy().astype("datetime64[s]").astype(np.int64), "open": d["open"].to_numpy(float),
                           "high": d["high"].to_numpy(float), "low": d["low"].to_numpy(float), "close": d["close"].to_numpy(float)}).dropna().reset_index(drop=True)
        A = mr_arrays(df)
        for t0, t1, r, _ in mr_sim(A, 0.0, COST[mk[sym]]):
            for nm, a, b in P:
                if a <= t0 < b and np.isfinite(r) and abs(r) < 50:
                    res[mk[sym]][nm].append(r)
    print("\n################ 1(b) 눌림 반등 — 주식·코인 전 종목 (종목별 매매, 비용 반영) ################")
    for m, d in res.items():
        print(f"  {m}: " + " · ".join(f"{nm} {len(v)}회 승률 {np.mean(np.array(v) > 0) * 100:.0f}% 1회 {np.mean(v):+.2f}R" for nm, v in d.items() if v))


def part23() -> None:
    from config import ROTATION_RULES
    from strategy_lab import Cfg, Lab, simulate, stats
    from backend.rotation import COST
    lab = Lab()
    PER = [("P1", "2020-03-01", "2022-01-01"), ("P2", "2022-01-01", "2024-01-01"), ("P3", "2024-01-01", "2027-01-01")]
    rows = []
    for m, spec in ROTATION_RULES.items():
        p = lab.panel(m, "2020-03-01", "2026-12-31")
        cal = pd.to_datetime(p["cal"])
        cfg = Cfg.parse(spec["rule"])
        base = simulate(p, cfg, spec["slots"], COST[m])["r"]
        eq = np.cumprod(1 + base)
        ma = pd.Series(eq).rolling(50, min_periods=50).mean().to_numpy()
        w = np.r_[1.0, np.where(eq[:-1] < ma[:-1], 0.5, 1.0)]
        V = {"지금": base, "2 테마+내 모멘텀 순위": simulate(p, cfg, spec["slots"], COST[m], rank="THEME")["r"],
             "2 테마 모멘텀만 순위": simulate(p, cfg, spec["slots"], COST[m], rank="THEMEONLY")["r"], "3 수익곡선<50일 평균이면 절반": base * w}
        for nm, r in V.items():
            a = stats(r, p["ppy"])
            rec = dict(시장=m, 방식=nm, 연=a["cagr"], 샤프=a["sharpe"], 낙폭=a["mdd"])
            for n, s0, e in PER:
                msk = np.asarray((cal >= s0) & (cal < e))
                st = stats(r[msk], p["ppy"])
                rec[f"{n}_연"], rec[f"{n}_샤프"] = st["cagr"], st["sharpe"]
            rows.append(rec)
    D = pd.DataFrame(rows)
    print("\n################ 2·3 주식·코인 순환 (현재 규칙) ################  ✅ 세 기간 샤프↑ · 📈 세 기간 연복리↑")
    for m, g in D.groupby("시장", sort=False):
        b = g.iloc[0]
        g = g.copy()
        g["세기간"] = [("✅" if all(r[f"{n}_샤프"] > b[f"{n}_샤프"] for n, _, _ in PER) else "") + ("📈" if all(r[f"{n}_연"] > b[f"{n}_연"] for n, _, _ in PER) else "") for _, r in g.iterrows()]
        print(f"▶ {m}\n" + g.drop(columns="시장").round(2).to_string(index=False))


if __name__ == "__main__":
    pd.set_option("display.width", 260)
    part1a()
    part1b()
    part23()
