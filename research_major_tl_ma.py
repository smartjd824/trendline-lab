"""노란 주요 추세선 × 이동평균선(20·40·60·120·200) 함께 쓰기 — 선물 롱 (1시간봉 2년 · 일봉 25년).

매수 = 주요 하락 추세선 돌파(종가) + 아래 조건 하나
  없음 · 200선 위·상승 · 20>60 · 20>60>120 · 200선 아래(바닥 반전) · 20선에서 1ATR 안(과열 아님)
  · 겹침(돌파 때 60선 또는 120선이 노란 선의 ±0.5ATR 안) · 순서(돌파 뒤 24봉 안 20↗60 골든크로스 때 매수)
매도 = 20선 · 40선 · 60선 · 120선 이탈 · 주요 상승 추세선 이탈 · 사다리(10-30-60) — 손절 1.5ATR(사다리 4ATR)
닿음: 2번 이상 / 3번 이상 · 비용 1틱+수수료 · 성과 R
기간: 1시간봉 앞 ~2025-11 / 뒤 2025-12~ · 일봉 2001~12 / 2013~19 / 2020~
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
from research_short_grid import features as sg_features, sim_short  # noqa: E402
from research_tlma_search import sim  # noqa: E402

TS = lambda s: int(pd.Timestamp(s, tz="UTC").timestamp())  # noqa: E731
STORE = ROOT / "futures_out" / "futures" / "store"
TF = {"1시간봉": dict(k=12, L=480, eras=[("앞", 0, TS("2025-12-01")), ("뒤", TS("2025-12-01"), 10**12)], warm=1000, brk=(50, 100), long=1000, month=480, time=48),
      "일봉": dict(k=5, L=250, eras=[("2001~12", 0, TS("2013-01-01")), ("2013~19", TS("2013-01-01"), TS("2020-01-01")), ("2020~", TS("2020-01-01"), 10**12)],
                  warm=250, brk=(20, 55), long=200, month=21, time=10)}


def shift(a, k=1):
    return np.r_[np.full(k, np.nan), a[:-k]]


def prep(df: pd.DataFrame, k: int, L: int) -> dict:
    o, h, l, c = (df[x].to_numpy(float) for x in ("open", "high", "low", "close"))
    pc = shift(c)
    tr = np.fmax(np.fmax(h - l, np.abs(h - pc)), np.abs(l - pc))
    atr = pd.Series(tr).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean().to_numpy()
    ma = {w: pd.Series(c).rolling(w, min_periods=w).mean().to_numpy() for w in (20, 40, 60, 120, 200)}
    dv, dt, _, _ = E.major_down_line(h, c, atr, k, L)
    K = 2 * float(np.nanmax(h))
    uv, ut, _, _ = E.major_down_line(K - l, K - c, atr, k, L)
    uv = K - uv
    with np.errstate(invalid="ignore"):
        brk = (c > dv) & (pc <= shift(dv))
        cond = {
            "없음": np.ones(len(c), bool),
            "200선 위·상승": (c > ma[200]) & (ma[200] > shift(ma[200], 10)),
            "20>60": ma[20] > ma[60],
            "20>60>120": (ma[20] > ma[60]) & (ma[60] > ma[120]),
            "200선 아래(바닥 반전)": c < ma[200],
            "20선에서 1ATR 안": np.abs(c - ma[20]) <= atr,
            "겹침(60·120선이 노란 선 근처)": (np.abs(ma[60] - dv) <= 0.5 * atr) | (np.abs(ma[120] - dv) <= 0.5 * atr),
        }
        gc = (ma[20] > ma[60]) & (shift(ma[20]) <= shift(ma[60]))
        exits = {f"{w}선 이탈": c < ma[w] for w in (20, 40, 60, 120)}
        exits["상승 추세선 이탈"] = (c < uv) & (pc >= shift(uv))
    nz = lambda x: np.nan_to_num(np.asarray(x, float)).astype(bool)  # noqa: E731
    D = dict(o=o, h=h, l=l, c=c, atr=atr, t=df["ts_utc"].to_numpy(np.int64))
    return dict(D=D, brk=nz(brk), dt=dt, cond={k_: nz(v) for k_, v in cond.items()}, gc=nz(gc), exits={k_: nz(v) for k_, v in exits.items()})


def seq_signal(brk: np.ndarray, gc: np.ndarray, win: int = 24) -> np.ndarray:
    """돌파 뒤 win봉 안에 20↗60 골든크로스가 나오면 그 봉에 매수 신호."""
    recent = pd.Series(brk.astype(float)).rolling(win, min_periods=1).max().to_numpy() > 0
    return gc & recent


def main() -> None:
    pd.set_option("display.width", 280); pd.set_option("display.max_rows", 400)
    rows = []
    for tfn, tf in TF.items():
        for spec in E.FUTURES:
            if tfn == "1시간봉":
                raw = pd.read_csv(STORE / "continuous" / f"{spec['symbol'].replace('=', '_')}_60m.csv")
                df, _ = E.apply_rolls(raw[["ts_utc", "open", "high", "low", "close"]], E.detect_rolls(spec, raw, STORE, []))
                df = df.reset_index(drop=True)
            else:
                df = E.yahoo_history(spec["symbol"], "max", "1d").iloc[:-1].reset_index(drop=True)
            P = prep(df, tf["k"], tf["L"])
            Fm = sg_features(mirror(df).reset_index(drop=True), tf)       # 사다리 매도용 (가격 뒤집어 숏 시뮬레이터)
            for mt in (2, 3):
                strong = P["brk"] & (P["dt"] >= mt)
                sigs = {cn: strong & cm for cn, cm in P["cond"].items()}
                sigs["순서(돌파 뒤 20↗60)"] = seq_signal(strong, P["gc"])
                for (cn, sig), exn in itertools.product(sigs.items(), list(P["exits"]) + ["사다리 10-30-60"]):
                    if exn == "사다리 10-30-60":
                        tr = sim_short(Fm, sig, "LADF", spec, tf)
                        t = np.array([x["t"] for x in tr]); r = np.array([x["r"] for x in tr])
                    else:
                        t, r = sim(P["D"], sig, P["exits"][exn], 1.5, spec)
                    rec = dict(봉=tfn, 종목=spec["code"], 닿음=f"{mt}+", 조건=cn, 매도=exn, 거래=len(r), R=r.sum())
                    for nm, a, b in tf["eras"]:
                        m = (t >= a) & (t < b) if len(t) else np.array([], bool)
                        rec[nm] = r[m].sum() if len(r) else 0.0
                    rows.append(rec)
            print(tfn, spec["code"], "완료", flush=True)
    D = pd.DataFrame(rows)
    D.to_csv(ROOT / "research_out" / "major_tl_ma.csv", index=False)
    for tfn, tf in TF.items():
        g = D[D.봉 == tfn]
        en = [e[0] for e in tf["eras"]]
        a = g.groupby(["닿음", "조건", "매도"]).agg(거래=("거래", "sum"), R=("R", "sum"), 플러스종목=("R", lambda x: int((x > 0).sum())),
                                              **{e: (e, "sum") for e in en}).reset_index()
        a["평균R"] = a.R / a.거래.replace(0, np.nan)
        a["모든기간+"] = (a[en] > 0).all(axis=1) & (a.플러스종목 == 3)
        print(f"\n################ {tfn} (3종목 합) ################")
        base = a[(a.조건 == "없음")].sort_values("R", ascending=False)
        print("▶ 조건 없이 노란 선 돌파만 (매도별)")
        print(base.round(2).to_string(index=False))
        print("▶ 모든 기간·3종목 플러스 조합 — 1회 평균 상위 20 (거래 30회 이상)")
        print(a[a["모든기간+"] & (a.거래 >= 30)].sort_values("평균R", ascending=False).head(20).round(2).to_string(index=False))
        print("▶ 조건별 평균 (모든 매도·닿음 평균): 1회 평균R · 모든기간+ 비율")
        s = a.groupby("조건").agg(평균R=("평균R", "mean"), 거래=("거래", "mean"), 통과비율=("모든기간+", "mean"))
        print(s.sort_values("평균R", ascending=False).round(3).to_string())
        print("▶ 매도별 평균")
        print(a.groupby("매도").agg(평균R=("평균R", "mean"), 통과비율=("모든기간+", "mean")).sort_values("평균R", ascending=False).round(3).to_string())


if __name__ == "__main__":
    main()
