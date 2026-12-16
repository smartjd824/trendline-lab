"""'주요 추세선'(사람이 긋는 방식) 자동 그리기 + 돌파 매매 시험.

주요 하락 추세선 (저항, 고가 기준) — 봉 t에서 t-1까지 자료만 사용 (미래 정보 없음)
  1) 스윙 고점: 좌우 k봉 중 가장 높은 봉 (오른쪽 k봉이 지나야 확정)
  2) 시작점 후보: 최근 L봉 안의 스윙 고점 중 '그 뒤로 이보다 높은 고가가 없는' 큰 꼭지
  3) 시작점에서 뒤의 스윙 고점들로 그은 선 중 가장 완만한 것 (= 모든 뒤 스윙 고점이 선 아래) — 노란 선처럼 꼭지와 낮아진 고점을 이음
  4) 시작점 뒤로 종가가 한 번도 선 위로 마감하지 않았어야 '살아 있는 선'
  5) 닿은 스윙 고점 수(0.3 ATR 안) 가장 많은 선 → 같으면 더 오래된(긴) 선
  돌파 = 종가가 선 위로 마감 (직전 봉은 선 아래)
주요 상승 추세선 (지지, 저가 기준) = 위를 위아래 뒤집은 것 → 이탈 = 종가가 선 아래로 마감
시험 (롱): 매수 = 주요 하락 추세선 돌파 (닿은 고점 2개 이상 / 3개 이상) · 매도 = 주요 상승 추세선 이탈 / 20선 / 사다리 10-30-60 / 3ATR 추적
  비교: 지금 사다리(1시간봉) · 일봉 돌파(일봉)
자료: 선물 1시간봉 2년 (k=12, L=480) · 일봉 25년 (k=5, L=250)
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
from research_short_grid import entries as base_entries, features, sim_short  # noqa: E402

TS = lambda s: int(pd.Timestamp(s, tz="UTC").timestamp())  # noqa: E731


def major_down_line(h: np.ndarray, c: np.ndarray, atr: np.ndarray, k: int, L: int, min_touch: int = 2):
    """각 봉 t의 주요 하락 추세선 값 (t-1까지 자료로 그은 선을 t로 연장). 돌려줌: (선 값, 닿은 수, 시작점)"""
    n = len(h)
    val = np.full(n, np.nan); touch = np.zeros(n, int); anc = np.full(n, -1)
    piv = []                                     # 확정된 스윙 고점 인덱스
    for t in range(2 * k + 2, n):
        i = t - 1 - k                              # t-1 시점에 확정되는 후보
        if h[i] == h[i - k:i + k + 1].max():
            piv.append(i)
        lo_i = t - L
        P = [p for p in piv if p >= lo_i]
        if len(P) < 2:
            continue
        best = None
        hmax_after = -np.inf
        for a in reversed(P):                      # 오른쪽부터: '뒤로 더 높은 고가 없음' 확인
            seg_max = h[a + 1:t].max() if a + 1 < t else -np.inf
            if h[a] < seg_max:
                continue
            later = [b for b in P if b > a + k]
            if not later:
                continue
            sl = max((h[b] - h[a]) / (b - a) for b in later)
            if sl >= 0:
                continue                           # 하락 추세선만
            xs = np.arange(a, t)
            line = h[a] + sl * (xs - a)
            if (c[a:t] > line + 1e-12).any():
                continue                           # 이미 깨진 선
            tol = 0.3 * np.nanmedian(atr[max(0, t - 50):t])
            tc = sum(1 for p in P if p >= a and abs(h[p] - (h[a] + sl * (p - a))) <= tol)
            cand = (tc, -a, a, sl)
            if tc >= min_touch and (best is None or cand > best):
                best = cand
        if best:
            tc, _, a, sl = best
            val[t] = h[a] + sl * (t - a); touch[t] = tc; anc[t] = a
    return val, touch, anc


def signals(df: pd.DataFrame, k: int, L: int):
    h, l, c = (df[x].to_numpy(float) for x in ("high", "low", "close"))
    pc = np.r_[np.nan, c[:-1]]
    tr = np.fmax(np.fmax(h - l, np.abs(h - pc)), np.abs(l - pc))
    atr = pd.Series(tr).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean().to_numpy()
    dv, dt, _ = major_down_line(h, c, atr, k, L)
    # 상승 추세선 = 뒤집어서 같은 계산
    K = 2 * np.nanmax(h)
    uv, ut, _ = major_down_line(K - l, K - c, atr, k, L)
    uv = K - uv
    pdv, puv = np.r_[np.nan, dv[:-1]], np.r_[np.nan, uv[:-1]]
    with np.errstate(invalid="ignore"):
        brk_up = (c > dv) & (pc <= pdv)
        brk_dn = (c < uv) & (pc >= puv)
    return dict(brk_up2=np.nan_to_num(brk_up & (dt >= 2)).astype(bool), brk_up3=np.nan_to_num(brk_up & (dt >= 3)).astype(bool),
                brk_dn=np.nan_to_num(brk_dn).astype(bool), touches=dt)


def main() -> None:
    pd.set_option("display.width", 260)
    store = Path(sys.argv[1])
    TF = {"1시간봉": dict(brk=(50, 100), long=1000, month=480, time=48, warm=1000, k=12, L=480, split=TS("2025-12-01")),
          "일봉": dict(brk=(20, 55), long=200, month=21, time=10, warm=250, k=5, L=250, split=TS("2013-01-01"))}
    rows = []
    for tfn, tf in TF.items():
        for spec in E.FUTURES:
            if tfn == "1시간봉":
                raw = pd.read_csv(store / "continuous" / f"{spec['symbol'].replace('=', '_')}_60m.csv")
                df, _ = E.apply_rolls(raw[["ts_utc", "open", "high", "low", "close"]], E.detect_rolls(spec, raw, store, []))
                df = df.reset_index(drop=True)
            else:
                df = E.yahoo_history(spec["symbol"], "max", "1d").iloc[:-1].reset_index(drop=True)
            S = signals(df, tf["k"], tf["L"])
            # 롱 = 뒤집은 가격에 숏 시뮬레이터 (research_short_grid 방식)
            Fm = features(mirror(df).reset_index(drop=True), tf)
            base = base_entries(Fm, tf)
            n_years = (df.ts_utc.iloc[-1] - df.ts_utc.iloc[tf["warm"]]) / 86400 / 365
            # 매도 '주요 상승 추세선 이탈'을 시뮬레이터 매도로 쓰려면 별도 처리 → 20선·사다리·추적·주요선 이탈(사용자 정의)
            ents = {"주요 하락선 돌파 (닿음 2+)": S["brk_up2"], "주요 하락선 돌파 (닿음 3+)": S["brk_up3"],
                    ("사다리(기존)" if tfn == "1시간봉" else "일봉 돌파(기존)"): base["DC_SET"] if tfn == "1시간봉" else base["BRK20"]}
            for (en, sig), ex in itertools.product(ents.items(), ("S20", "S50", "LADF", "CH3")):
                tr = sim_short(Fm, sig, ex, spec, tf)
                t = np.array([x["t"] for x in tr]); r = np.array([x["r"] for x in tr])
                b = t >= tf["split"] if len(t) else np.array([], bool)
                cum = np.cumsum(r) if len(r) else np.zeros(1)
                rows.append(dict(봉=tfn, 종목=spec["code"], 매수=en, 매도=ex, 거래=len(r), 연간=len(r) / n_years, 승률=(r > 0).mean() * 100 if len(r) else np.nan,
                                 평균R=r.mean() if len(r) else np.nan, R=r.sum(), 앞R=r[~b].sum() if len(r) else 0, 뒤R=r[b].sum() if len(r) else 0,
                                 최대손실R=float(np.max(np.maximum.accumulate(np.r_[0, cum]) - np.r_[0, cum]))))
            print(tfn, spec["code"], f"돌파 신호 {int(S['brk_up2'].sum())}번 (3+ {int(S['brk_up3'].sum())}) · 이탈 {int(S['brk_dn'].sum())}", flush=True)
    D = pd.DataFrame(rows)
    D.to_csv(ROOT / "research_out" / "major_tl.csv", index=False)
    for tfn, g in D.groupby("봉", sort=False):
        print(f"\n################ {tfn} ################")
        a = g.groupby(["매수", "매도"]).agg(거래=("거래", "sum"), 연간=("연간", "sum"), R=("R", "sum"), 앞R=("앞R", "sum"), 뒤R=("뒤R", "sum"),
                                         플러스종목=("R", lambda x: int((x > 0).sum())), 최대손실R=("최대손실R", "sum")).reset_index()
        a["평균R"] = a.R / a.거래
        print(a.sort_values("R", ascending=False).round(2).to_string(index=False))
        print("  종목별 (매도 LADF):")
        print(g[g.매도 == "LADF"].pivot_table(index="매수", columns="종목", values="R").round(1).to_string())


if __name__ == "__main__":
    main()
