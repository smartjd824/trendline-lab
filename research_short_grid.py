"""선물 숏(매도 진입)은 언제 통하나 — 진입 규칙 × 하락장 필터 × 청산 방식 전수 비교.

자료
  1시간봉: 최근 약 2년 (월물 보정) · 앞(학습) ~2025-11 / 뒤(시험) 2025-12~
  일봉   : 2010~ (야후 연속월물, 월물 보정 없음) · 앞(학습) 2010~2019 / 뒤(시험) 2020~ (2020 폭락·2022 약세장 포함)
진입 (신호 봉 종가 판단 → 다음 봉 시가 숏)
  DC      20선↘40선 데드크로스
  DC_SET  준비(주가<5<40<20) 뒤 데드크로스 (지금 사다리 매수의 거울)
  X200    종가가 200선을 아래로 뚫음
  LOSE120 120선 위 10봉 이상 → 아래로 내려와 3봉 버팀 (120선 회복의 거울)
  BRK_N   최근 N봉 최저가 아래로 마감 (지지 이탈, N=1시간봉 50·100 / 일봉 20·55)
  PB20    하락 정배열(20<50<200) 중 20선까지 반등했다가 다시 아래로 마감 (되돌림 실패)
  RSI60   하락 정배열 중 RSI가 60 위에서 아래로 (반등 끝)
  SLP     20선 기울기 하락 전환 & 200선 아래 & 200선 하락 (지금 기울기 매수의 거울)
  BLOW    급등 과열 반락: 20선 + 3ATR 위까지 갔다가(최근 5봉) 전 봉 저가 아래로 마감 (역추세)
하락장 필터
  없음 / 200선 아래·하락 / 긴선 아래·하락 (1시간봉 1000봉≈2달 · 일봉 200일) / 크게 하락 (긴선 아래 + 최근 1달 -5%)
청산
  S20   손절 1.5ATR · 종가 > 20선이면 되사기       S50  손절 1.5ATR · 종가 > 50선
  LAD   사다리 30→100→250 (거울, 단계 유지) · 비상 손절 4ATR    LADF  사다리 10→30→60
  T2R   손절 1.5ATR · 목표 3ATR(2R)               CH3  최저가 + 3ATR 따라 내려가는 손절
  TIME  손절 1.5ATR · 48봉(일봉 10봉) 뒤 청산
비용: 미끄러짐 진입·청산 1틱씩(+손절 1틱) + 마이크로 수수료. 성과는 R(=1.5ATR 위험 1개 단위)와 마이크로 1계약 달러.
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

TF = {
    "1시간봉": dict(split=pd.Timestamp("2025-12-01", tz="UTC").timestamp(), brk=(50, 100), long=1000, month=480, time=48, warm=1000),
    "일봉": dict(split=pd.Timestamp("2020-01-01", tz="UTC").timestamp(), brk=(20, 55), long=200, month=21, time=10, warm=250),
}
EXITS = ["S20", "S50", "LAD", "LADF", "T2R", "CH3", "TIME"]
FILTERS = ["없음", "200선↓", "긴선↓", "크게↓"]


def sma(x: pd.Series, w: int) -> np.ndarray:
    return x.rolling(w, min_periods=w).mean().to_numpy()


def prev(a: np.ndarray, k: int = 1) -> np.ndarray:
    return np.r_[np.full(k, np.nan), a[:-k]]


def features(df: pd.DataFrame, tf: dict) -> dict:
    c = df["close"].astype(float)
    F = {k: df[k].to_numpy(float) for k in ("open", "high", "low", "close")}
    F["t"] = df["ts_utc"].to_numpy(np.int64)
    for w in sorted({5, 10, 20, 30, 40, 50, 60, 100, 120, 200, 250, tf["long"]}):
        F[w] = sma(c, w)
    pc = c.shift(1)
    tr = pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()], axis=1).max(axis=1)
    F["atr"] = tr.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean().to_numpy()
    d = c.diff()
    g = d.clip(lower=0).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    l_ = (-d).clip(lower=0).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    F["rsi"] = (100 - 100 / (1 + g / l_.replace(0, np.nan))).fillna(100).to_numpy()
    return F


def entries(F: dict, tf: dict) -> dict[str, np.ndarray]:
    c, l, h = F["close"], F["low"], F["high"]
    m5, m20, m40, m50, m120, m200 = F[5], F[20], F[40], F[50], F[120], F[200]
    E_ = {}
    dc = (prev(m20) >= prev(m40)) & (m20 < m40)
    E_["DC"] = dc
    setup = (c < m5) & (m5 < m40) & (m40 < m20)
    recent = pd.Series(setup).rolling(50, min_periods=1).max().shift(1).fillna(0).to_numpy().astype(bool)
    E_["DC_SET"] = dc & recent
    E_["X200"] = (prev(F["close"]) >= prev(m200)) & (c < m200)
    above = c > m120
    below = c < m120
    run_above = pd.Series(above.astype(int)).groupby((~above).cumsum()).cumsum().to_numpy()
    run_below = pd.Series(below.astype(int)).groupby((~below).cumsum()).cumsum().to_numpy()
    prev_above = np.zeros(len(c), int)
    for t in range(1, len(c)):
        prev_above[t] = run_above[t - 1] if below[t] and not below[t - 1] else (prev_above[t - 1] if below[t] else 0)
    E_["LOSE120"] = (prev_above >= 10) & (run_below == 3)
    for n in tf["brk"]:
        lo = pd.Series(l).rolling(n, min_periods=n).min().shift(1).to_numpy()
        E_[f"BRK{n}"] = (c < lo) & (prev(c) >= prev(lo))
    down = (m20 < m50) & (m50 < m200)
    touched = pd.Series(h >= m20).rolling(3, min_periods=1).max().to_numpy().astype(bool)
    E_["PB20"] = down & touched & (c < m20) & (c < prev(l))
    E_["RSI60"] = down & (prev(F["rsi"]) >= 60) & (F["rsi"] < 60)
    s20 = (m20 - prev(m20, 3)) / F["atr"]
    E_["SLP"] = (prev(s20) >= 0) & (s20 < 0) & (c < m200) & (m200 < prev(m200, 10)) & (F["rsi"] <= 50)
    hot = pd.Series(h > m20 + 3 * F["atr"]).rolling(5, min_periods=1).max().to_numpy().astype(bool)
    E_["BLOW"] = hot & (c < prev(l)) & (prev(c) >= prev(prev(l)))
    return {k: np.nan_to_num(v.astype(float)).astype(bool) for k, v in E_.items()}


def filters(F: dict, tf: dict) -> dict[str, np.ndarray]:
    c, m200, ml = F["close"], F[200], F[tf["long"]]
    ret_m = c / prev(c, tf["month"]) - 1
    out = {"없음": np.ones(len(c), bool),
           "200선↓": (c < m200) & (m200 < prev(m200, 10)),
           "긴선↓": (c < ml) & (ml < prev(ml, 10))}
    out["크게↓"] = out["긴선↓"] & (ret_m < -0.05)
    return {k: np.nan_to_num(v.astype(float)).astype(bool) for k, v in out.items()}


def sim_short(F: dict, sig: np.ndarray, ex: str, spec: dict, tf: dict) -> list[dict]:
    o, h, l, c, atr = F["open"], F["high"], F["low"], F["close"], F["atr"]
    tick, mtv, comm = spec["tick"], spec["micro_tick_value"], spec["comm_micro"]
    lad = {"LAD": (30, 100, 250), "LADF": (10, 30, 60)}.get(ex)
    n = len(c)
    out = []
    i = tf["warm"]
    while i < n - 1:
        if not sig[i] or not np.isfinite(atr[i]):
            i += 1
            continue
        ei, ep, a = i + 1, o[i + 1], atr[i]
        risk = 1.5 * a
        stop = ep + (4.0 * a if lad else (3.0 * a if ex == "CH3" else risk))
        tgt = ep - 3.0 * a if ex == "T2R" else -np.inf
        low_since, stage = ep, 0
        j, xp, stopped = ei, None, False
        while j < n:
            if ex == "CH3":
                stop = min(stop, low_since + 3.0 * a)
            if j > ei and o[j] >= stop:
                xp, stopped = o[j], True; break
            if h[j] >= stop:
                xp, stopped = stop, True; break
            if l[j] <= tgt:
                xp = min(o[j], tgt) if j > ei else tgt; break
            low_since = min(low_since, l[j])
            if j + 1 < n:
                if ex in ("S20", "S50") and c[j] > F[20 if ex == "S20" else 50][j]:
                    xp = o[j + 1]; j += 1; break
                if lad:
                    st = 0
                    while st + 1 < len(lad) and F[lad[st]][j] <= F[lad[st + 1]][j]:
                        st += 1
                    stage = max(stage, st)
                    if c[j] > F[lad[stage]][j]:
                        xp = o[j + 1]; j += 1; break
                if ex == "TIME" and j - ei + 1 >= tf["time"]:
                    xp = o[j + 1]; j += 1; break
            j += 1
        if xp is None:
            xp, j = c[-1], n - 1
        ticks = (ep - xp) / tick - 2 - (1 if stopped else 0)
        out.append(dict(t=int(F["t"][ei]), r=(ep - xp - (2 + stopped) * tick) / risk, usd=ticks * mtv - comm))
        i = max(j, i + 1)
    return out


def load(tfname: str, spec: dict, store: Path) -> pd.DataFrame:
    if tfname == "1시간봉":
        raw = E.yahoo_history(spec["symbol"], "730d", "60m").iloc[:-1]
        adj, _ = E.apply_rolls(raw, E.detect_rolls(spec, raw, store, []))
        return adj
    d = E.yahoo_history(spec["symbol"], "max", "1d")
    return d[d["ts_utc"] >= pd.Timestamp("2009-01-01", tz="UTC").timestamp()].iloc[:-1].reset_index(drop=True)


def main() -> None:
    pd.set_option("display.width", 260); pd.set_option("display.max_rows", 300)
    store = ROOT / "research_out" / "fstore"
    store.mkdir(parents=True, exist_ok=True)
    rows = []
    for tfname, tf in TF.items():
        for spec in E.FUTURES:
            df = load(tfname, spec, store)
            F = features(df, tf)
            EN, FI = entries(F, tf), filters(F, tf)
            bh = (F["close"][-1] / F["close"][tf["warm"]] - 1) * 100
            print(f"{tfname} {spec['code']} {len(df)}봉 · 기간 중 가격 {bh:+.0f}%", flush=True)
            for (en, s), (fn, f), ex in itertools.product(EN.items(), FI.items(), EXITS):
                tr = sim_short(F, s & f, ex, spec, tf)
                r = np.array([x["r"] for x in tr]); u = np.array([x["usd"] for x in tr]); t = np.array([x["t"] for x in tr])
                b = t >= tf["split"] if len(t) else np.array([], bool)
                cum = np.cumsum(r) if len(r) else np.array([0.0])
                rows.append(dict(봉=tfname, 종목=spec["code"], 진입=en, 필터=fn,청산=ex, 거래=len(r),
                                 승률=(r > 0).mean() * 100 if len(r) else np.nan, R합=r.sum(), 평균R=r.mean() if len(r) else np.nan,
                                 최대손실R=float(np.max(np.maximum.accumulate(np.r_[0, cum]) - np.r_[0, cum])),
                                 앞거래=int((~b).sum()), 앞R=r[~b].sum(), 앞평균R=r[~b].mean() if (~b).any() else np.nan,
                                 뒤거래=int(b.sum()), 뒤R=r[b].sum(), 뒤평균R=r[b].mean() if b.any() else np.nan,
                                 뒤승률=(r[b] > 0).mean() * 100 if b.any() else np.nan, 달러=u.sum(), 뒤달러=u[b].sum()))
    D = pd.DataFrame(rows)
    D.to_csv(ROOT / "research_out" / "short_grid.csv", index=False)
    report(D)


def report(D: pd.DataFrame) -> None:
    cols = ["진입", "필터", "청산", "거래", "승률", "평균R", "최대손실R", "앞거래", "앞평균R", "뒤거래", "뒤평균R", "뒤승률", "뒤R", "뒤달러"]
    for tfname, g in D.groupby("봉", sort=False):
        print(f"\n################ {tfname} ################")
        # 3종목 합 (같은 조합) — 종목 하나에만 맞는 규칙을 피하려고
        agg = g.groupby(["진입", "필터", "청산"]).agg(거래=("거래", "sum"), R합=("R합", "sum"), 앞R=("앞R", "sum"), 앞거래=("앞거래", "sum"),
                                                  뒤R=("뒤R", "sum"), 뒤거래=("뒤거래", "sum"), 뒤달러=("뒤달러", "sum"),
                                                  플러스종목_앞=("앞R", lambda x: int((x > 0).sum())), 플러스종목_뒤=("뒤R", lambda x: int((x > 0).sum())))
        agg["앞평균R"] = agg.앞R / agg.앞거래.replace(0, np.nan)
        agg["뒤평균R"] = agg.뒤R / agg.뒤거래.replace(0, np.nan)
        agg = agg.reset_index()
        print(f"  조합 {len(agg)}개 · 앞(학습) 3종목 합 R>0: {(agg.앞R > 0).mean() * 100:.0f}% · 뒤(시험) R>0: {(agg.뒤R > 0).mean() * 100:.0f}% · "
              f"앞-뒤 순위 상관 {agg[['앞평균R', '뒤평균R']].corr(method='spearman').iloc[0, 1]:+.2f}")
        print("  ▶ 앞(학습) 평균R 상위 12 (앞 거래 30건 이상) → 뒤(시험) 성적")
        top = agg[agg.앞거래 >= 30].sort_values("앞평균R", ascending=False).head(12)
        print(top[["진입", "필터", "청산", "앞거래", "앞평균R", "플러스종목_앞", "뒤거래", "뒤평균R", "뒤R", "플러스종목_뒤", "뒤달러"]].round(2).to_string(index=False))
        for key in ("진입", "필터", "청산"):
            s = agg.groupby(key)[["앞R", "뒤R"]].mean().round(1)
            s["앞 R>0 비율"] = agg.groupby(key).apply(lambda x: (x.앞R > 0).mean() * 100).round(0)
            s["뒤 R>0 비율"] = agg.groupby(key).apply(lambda x: (x.뒤R > 0).mean() * 100).round(0)
            print(f"  ▶ {key}별 평균 (3종목 합 R)\n" + s.sort_values("앞R", ascending=False).to_string())
        print("  ▶ 종목별: 앞·뒤 모두 플러스인 조합 수 (앞 거래 10건 이상)")
        ok = g[(g.앞거래 >= 10) & (g.앞R > 0) & (g.뒤R > 0)]
        print("   " + " · ".join(f"{c}: {len(ok[ok.종목 == c])}/{len(g[(g.종목 == c) & (g.앞거래 >= 10)])}" for c in g.종목.unique()))
        for c in g.종목.unique():
            x = ok[ok.종목 == c].sort_values("앞평균R", ascending=False).head(5)
            if len(x):
                print(f"   [{c}] 앞·뒤 모두 플러스 상위 5\n" + x[cols].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
