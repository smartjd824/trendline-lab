"""노란 주요 추세선의 '길이' 시험 — 얼마나 먼 꼭지까지 보고(L), 고점을 얼마나 크게 볼지(k) · 돌파된 선의 실제 길이별 성적.

A. 설정 격자: 1시간봉 L = 240·480(지금)·960·1440·2400봉 (10·20·40·60·100일) × k = 6·12(지금)·24
             일봉   L = 120·250(지금)·500·1000일 × k = 3·5(지금)·10
B. 길이별: 가장 넓게(L 최대, k 지금) 그린 뒤, 돌파 순간의 선 길이(꼭지 → 돌파) 구간별 성적
매수: 노란 선(닿음 2번+ / 3번+) 위로 종가 마감 · 매도: 사다리 10-30-60 (비상 손절 4ATR) · 선물 3종목 롱 · 비용 1틱+수수료
기간: 1시간봉 앞 ~2025-11 / 뒤 · 일봉 2001~12 / 2013~19 / 2020~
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

TS = lambda s: int(pd.Timestamp(s, tz="UTC").timestamp())  # noqa: E731
STORE = ROOT / "futures_out" / "futures" / "store"


def fast_down_line(h, c, atr, k, L, min_touch=2):
    """engine.major_down_line과 같은 규칙, 긴 L에서도 빠르게 (꼭지 확인을 오른쪽부터 누적 최대로)."""
    n = len(h)
    val = np.full(n, np.nan); touch = np.zeros(n, int); age = np.zeros(n, int)
    piv: list[int] = []
    for t in range(2 * k + 2, n):
        i = t - 1 - k
        if h[i] == h[i - k:i + k + 1].max():
            piv.append(i)
        while piv and piv[0] < t - L:
            piv.pop(0)
        if len(piv) < 2:
            continue
        P = np.array(piv)
        Ph = h[P]
        tol = 0.3 * np.nanmedian(atr[max(0, t - 50):t])
        best = None
        cur, j_end = -np.inf, t
        for idx in range(len(P) - 1, -1, -1):
            a = P[idx]
            if a + 1 < j_end:
                cur = max(cur, h[a + 1:j_end].max())
            j_end = a + 1
            if h[a] < cur:
                continue
            m = P > a + k
            if not m.any():
                continue
            sl = ((Ph[m] - h[a]) / (P[m] - a)).max()
            if sl >= 0:
                continue
            if (c[a:t] > h[a] + sl * (np.arange(a, t) - a) + 1e-12).any():
                continue
            mm = P >= a
            tc = int((np.abs(Ph[mm] - (h[a] + sl * (P[mm] - a))) <= tol).sum())
            cand = (tc, -a, a, sl)
            if tc >= min_touch and (best is None or cand > best):
                best = cand
        if best:
            tc, _, a, sl = best
            val[t], touch[t], age[t] = h[a] + sl * (t - a), tc, t - a
    return val, touch, age


def load(tfn, spec):
    if tfn == "1시간봉":
        raw = pd.read_csv(STORE / "continuous" / f"{spec['symbol'].replace('=', '_')}_60m.csv")
        df, _ = E.apply_rolls(raw[["ts_utc", "open", "high", "low", "close"]], E.detect_rolls(spec, raw, STORE, []))
        return df.reset_index(drop=True)
    return E.yahoo_history(spec["symbol"], "max", "1d").iloc[:-1].reset_index(drop=True)


def main() -> None:
    pd.set_option("display.width", 260); pd.set_option("display.max_rows", 200)
    CFG = {"1시간봉": dict(Ls=[240, 480, 960, 1440, 2400], ks=[6, 12, 24], k0=12, warm=1000, brk=(50, 100), long=1000, month=480, time=48,
                         eras=[("앞", 0, TS("2025-12-01")), ("뒤", TS("2025-12-01"), 10**12)],
                         buckets=[0, 120, 240, 480, 960, 10**9], blabel=["1주 미만", "1~2주", "2~4주", "1~2달", "2달 이상"]),
           "일봉": dict(Ls=[120, 250, 500, 1000], ks=[3, 5, 10], k0=5, warm=250, brk=(20, 55), long=200, month=21, time=10,
                       eras=[("2001~12", 0, TS("2013-01-01")), ("2013~19", TS("2013-01-01"), TS("2020-01-01")), ("2020~", TS("2020-01-01"), 10**12)],
                       buckets=[0, 60, 125, 250, 500, 10**9], blabel=["3달 미만", "3~6달", "6달~1년", "1~2년", "2년 이상"])}
    rows, brows = [], []
    for tfn, cf in CFG.items():
        for spec in E.FUTURES:
            df = load(tfn, spec)
            h, l, c = (df[x].to_numpy(float) for x in ("high", "low", "close"))
            pc = np.r_[np.nan, c[:-1]]
            tr = np.fmax(np.fmax(h - l, np.abs(h - pc)), np.abs(l - pc))
            atr = pd.Series(tr).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean().to_numpy()
            Fm = sgf(mirror(df).reset_index(drop=True), cf)
            for k in cf["ks"]:
                for L in cf["Ls"]:
                    v, tc, age = fast_down_line(h, c, atr, k, L)
                    with np.errstate(invalid="ignore"):
                        brk = np.nan_to_num((c > v) & (pc <= np.r_[np.nan, v[:-1]])).astype(bool)
                    for mt in (2, 3):
                        sig = brk & (tc >= mt)
                        tr_ = sim_short(Fm, sig, "LADF", spec, cf)
                        t = np.array([x["t"] for x in tr_]); r = np.array([x["r"] for x in tr_])
                        rec = dict(봉=tfn, 종목=spec["code"], k=k, L=L, 닿음=f"{mt}+", 거래=len(r), R=r.sum())
                        for nm, a, b in cf["eras"]:
                            m = (t >= a) & (t < b) if len(t) else np.array([], bool)
                            rec[nm] = r[m].sum() if len(r) else 0.0
                        rows.append(rec)
                        if k == cf["k0"] and L == cf["Ls"][-1]:
                            # 돌파 순간 선 길이별
                            ts_all = Fm["t"]
                            for x in tr_:
                                ei = int(np.searchsorted(ts_all, x["t"]))
                                ag = age[ei - 1] if ei >= 1 else 0
                                bi = int(np.searchsorted(cf["buckets"], ag, side="right")) - 1
                                brows.append(dict(봉=tfn, 종목=spec["code"], 닿음=f"{mt}+", 길이=cf["blabel"][min(bi, len(cf["blabel"]) - 1)], 길이순=bi, r=x["r"], t=x["t"]))
            print(tfn, spec["code"], "완료", flush=True)
    D = pd.DataFrame(rows); B = pd.DataFrame(brows)
    D.to_csv(ROOT / "research_out" / "major_tl_length.csv", index=False)
    for tfn, cf in CFG.items():
        en = [e[0] for e in cf["eras"]]
        g = D[D.봉 == tfn]
        a = g.groupby(["닿음", "k", "L"]).agg(거래=("거래", "sum"), R=("R", "sum"), 플러스종목=("R", lambda x: int((x > 0).sum())), **{e: (e, "sum") for e in en}).reset_index()
        a["평균R"] = a.R / a.거래.replace(0, np.nan)
        a["모든기간+"] = (a[en] > 0).all(axis=1) & (a.플러스종목 == 3)
        print(f"\n################ {tfn} — 설정 격자 (3종목 합, 사다리 매도) · 지금 설정 k={cf['k0']}, L={cf['Ls'][1]} ################")
        for mt in ("2+", "3+"):
            x = a[a.닿음 == mt]
            print(f"▶ 닿음 {mt} — 1회 평균R (행 k · 열 L)")
            print(x.pivot(index="k", columns="L", values="평균R").round(2).to_string())
            print(f"   합계 R")
            print(x.pivot(index="k", columns="L", values="R").round(0).to_string())
            print(f"   모든 기간·3종목 플러스: " + ", ".join(f"k{r.k}·L{r.L}" for _, r in x[x["모든기간+"]].iterrows()))
        bb = B[B.봉 == tfn]
        print(f"▶ 돌파 순간 선 길이별 (가장 넓게 그린 설정 k={cf['k0']}, L={cf['Ls'][-1]})")
        for mt in ("2+", "3+"):
            s = bb[bb.닿음 == mt].groupby(["길이순", "길이"]).r.agg(거래="size", 승률=lambda v: (v > 0).mean() * 100, 평균R="mean", 합R="sum")
            print(f"   닿음 {mt}\n" + s.round(2).to_string())


if __name__ == "__main__":
    main()
