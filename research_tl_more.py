"""노란 주요 추세선을 쓰는 추가 아이디어 시험 — 선물 롱 (1시간봉 2년 · 일봉 25년).

기준: 노란 하락선(닿음 3번+ 1시간봉 / 2번+ 일봉) 위로 종가 마감
1 되돌림 매수  : 돌파 뒤 (1시간봉 48봉 · 일봉 20봉 안) 저가가 연장된 그 선 +0.25ATR까지 내려왔다 종가가 선 위 → 매수
2 확인 돌파    : (a) 종가 > 선 + 0.25ATR  (b) 두 봉 연속 선 위 마감 (두 번째 봉에 매수)
3 수렴 돌파    : 돌파 때 노란 하락선과 연노랑 상승선 간격 < 4ATR 이고 10봉 전보다 좁아짐
4 선 기울기    : 돌파한 선의 기울기(봉당, ATR 단위) — 완만(하위 1/3) · 중간 · 가파름(상위 1/3)
5 겹침(1시간봉): 일봉 큰 흐름 상승(50>200) · 최근 20일 안 일봉 노란 선 돌파
매도: 1시간봉 사다리 10-30-60 · 일봉 연노랑 상승선 이탈 (손절 1.5ATR, 사다리 4ATR)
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
import futures_engine.engine as E  # noqa: E402
from research_futures_short import mirror  # noqa: E402
from research_short_grid import features as sgf, sim_short  # noqa: E402
from research_tlma_search import sim  # noqa: E402

TS = lambda s: int(pd.Timestamp(s, tz="UTC").timestamp())  # noqa: E731
STORE = ROOT / "futures_out" / "futures" / "store"


def sh(a, k=1):
    return np.r_[np.full(k, np.nan), a[:-k]]


def lines(df, k, L):
    h, l, c = (df[x].to_numpy(float) for x in ("high", "low", "close"))
    pc = sh(c)
    tr = np.fmax(np.fmax(h - l, np.abs(h - pc)), np.abs(l - pc))
    atr = pd.Series(tr).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean().to_numpy()
    dv, dt, da, ds = E.major_down_line(h, c, atr, k, L)
    K = 2 * float(np.nanmax(h))
    uv, ut, _, _ = E.major_down_line(K - l, K - c, atr, k, L)
    uv = K - uv
    return h, l, c, atr, dv, dt, ds, uv


def signals(df, k, L, min_t, retest_n, daily_ctx=None):
    h, l, c, atr, dv, dt, ds, uv = lines(df, k, L)
    n = len(c)
    pc = sh(c)
    with np.errstate(invalid="ignore"):
        brk = (c > dv) & (pc <= sh(dv)) & (dt >= min_t)
    brk = np.nan_to_num(brk.astype(float)).astype(bool)
    S = {"기준: 돌파": brk}
    # 1 되돌림
    ret = np.zeros(n, bool)
    for t0 in np.flatnonzero(brk):
        v0, sl = dv[t0], ds[t0]
        for t in range(t0 + 2, min(n, t0 + retest_n)):
            lv = v0 + sl * (t - t0)
            if c[t] < lv - 0.5 * atr[t]:
                break                                       # 다시 선 아래로 확실히 → 실패
            if l[t] <= lv + 0.25 * atr[t] and c[t] > lv:
                ret[t] = True
                break
    S["1 되돌림 매수"] = ret
    with np.errstate(invalid="ignore"):
        S["2a 확인: 0.25ATR 위 마감"] = brk & (c > dv + 0.25 * atr)
        two = (c > dv) & (sh(c) > sh(dv)) & (sh(c, 2) <= sh(dv, 2)) & (sh(dt) >= min_t)
        S["2b 확인: 두 봉 연속 위"] = np.nan_to_num(two.astype(float)).astype(bool)
        gap = (dv - uv) / atr
        S["3 수렴 돌파"] = brk & np.nan_to_num((gap < 4) & (gap < sh(gap, 10))).astype(bool)
        slope_atr = -ds / atr
    sv = slope_atr[brk & np.isfinite(slope_atr)]
    if len(sv) > 6:
        q1, q2 = np.quantile(sv, [1 / 3, 2 / 3])
        S["4 완만한 선"] = brk & np.nan_to_num(slope_atr <= q1).astype(bool)
        S["4 중간 선"] = brk & np.nan_to_num((slope_atr > q1) & (slope_atr <= q2)).astype(bool)
        S["4 가파른 선"] = brk & np.nan_to_num(slope_atr > q2).astype(bool)
    if daily_ctx is not None:
        up, dbrk = daily_ctx
        S["5 겹침: 일봉 큰 흐름 상승"] = brk & up
        S["5 겹침: 일봉 노란 선도 최근 돌파"] = brk & dbrk
    return S, (c < uv) & (pc >= sh(uv))


def daily_context(spec, ts_hourly):
    """1시간봉 각 봉 시점에 '완성된 일봉' 기준: 큰 흐름 상승 · 최근 20일 안 일봉 노란 선 돌파."""
    d = E.yahoo_history(spec["symbol"], "max", "1d").iloc[:-1].reset_index(drop=True)
    c = d["close"]
    up = (c.rolling(50).mean() > c.rolling(200).mean()).to_numpy()
    h, l, cc, atr, dv, dt, ds, uv = lines(d, 5, 250)
    pc = sh(cc)
    with np.errstate(invalid="ignore"):
        b = np.nan_to_num(((cc > dv) & (pc <= sh(dv)) & (dt >= 2)).astype(float))
    recent = pd.Series(b).rolling(20, min_periods=1).max().to_numpy() > 0
    done = d["ts_utc"].to_numpy() + 18 * 3600
    i = np.searchsorted(done, ts_hourly, side="right") - 1
    ok = i >= 0
    return np.where(ok, up[np.clip(i, 0, None)], False).astype(bool), np.where(ok, recent[np.clip(i, 0, None)], False).astype(bool)


def main():
    pd.set_option("display.width", 260); pd.set_option("display.max_rows", 200)
    CFG = {"1시간봉": dict(k=12, L=480, min_t=3, retest=48, warm=1000, brk=(50, 100), long=1000, month=480, time=48,
                         eras=[("앞", 0, TS("2025-12-01")), ("뒤", TS("2025-12-01"), 10**12)]),
           "일봉": dict(k=5, L=250, min_t=2, retest=20, warm=250, brk=(20, 55), long=200, month=21, time=10,
                       eras=[("2001~12", 0, TS("2013-01-01")), ("2013~19", TS("2013-01-01"), TS("2020-01-01")), ("2020~", TS("2020-01-01"), 10**12)])}
    rows = []
    for tfn, cf in CFG.items():
        for spec in E.FUTURES:
            if tfn == "1시간봉":
                raw = pd.read_csv(STORE / "continuous" / f"{spec['symbol'].replace('=', '_')}_60m.csv")
                df, _ = E.apply_rolls(raw[["ts_utc", "open", "high", "low", "close"]], E.detect_rolls(spec, raw, STORE, []))
                df = df.reset_index(drop=True)
                ctx = daily_context(spec, df["ts_utc"].to_numpy())
            else:
                df = E.yahoo_history(spec["symbol"], "max", "1d").iloc[:-1].reset_index(drop=True)
                ctx = None
            S, upbrk = signals(df, cf["k"], cf["L"], cf["min_t"], cf["retest"], ctx)
            Fm = sgf(mirror(df).reset_index(drop=True), cf)
            o, l, c = (df[x].to_numpy(float) for x in ("open", "low", "close"))
            pc = sh(c)
            tr = np.fmax(np.fmax(df.high.to_numpy() - l, np.abs(df.high.to_numpy() - pc)), np.abs(l - pc))
            D = dict(o=o, l=l, c=c, atr=pd.Series(tr).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean().to_numpy(), t=df.ts_utc.to_numpy(np.int64))
            ex_up = np.nan_to_num(upbrk.astype(float)).astype(bool)
            for sn, sig in S.items():
                if tfn == "1시간봉":
                    trs = sim_short(Fm, sig, "LADF", spec, cf)
                    t = np.array([x["t"] for x in trs]); r = np.array([x["r"] for x in trs])
                else:
                    t, r = sim(D, sig, ex_up, 1.5, spec)
                rec = dict(봉=tfn, 종목=spec["code"], 방식=sn, 거래=len(r), R=r.sum(), 승=int((r > 0).sum()))
                for nm, a, b in cf["eras"]:
                    m = (t >= a) & (t < b) if len(t) else np.array([], bool)
                    rec[nm] = r[m].sum() if len(r) else 0.0
                rows.append(rec)
            print(tfn, spec["code"], "완료", flush=True)
    Dd = pd.DataFrame(rows)
    Dd.to_csv(ROOT / "research_out" / "tl_more.csv", index=False)
    for tfn, cf in CFG.items():
        en = [e[0] for e in cf["eras"]]
        g = Dd[Dd.봉 == tfn]
        a = g.groupby("방식", sort=False).agg(거래=("거래", "sum"), 승=("승", "sum"), R=("R", "sum"), 플러스종목=("R", lambda x: int((x > 0).sum())), **{e: (e, "sum") for e in en})
        a["승률"] = a.승 / a.거래.replace(0, np.nan) * 100
        a["평균R"] = a.R / a.거래.replace(0, np.nan)
        a["모든기간+"] = (a[en] > 0).all(axis=1) & (a.플러스종목 == 3)
        print(f"\n######## {tfn} (3종목 합) — 매도: {'사다리 10-30-60' if tfn == '1시간봉' else '연노랑 상승선 이탈'} ########")
        print(a.drop(columns="승").round(2).to_string())
        print("   종목별 R:")
        print(g.pivot_table(index="방식", columns="종목", values="R", sort=False).round(1).to_string())


if __name__ == "__main__":
    main()
