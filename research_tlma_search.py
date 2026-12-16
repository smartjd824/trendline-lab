"""추세선 × 이동평균선 조합 탐색 프로젝트 — 1단계: 선물 일봉 25년 (롱·숏).

재료
  추세선 10개 = 길이 5가지(20·45·90·180·365봉) × 상방(고가 바깥 접선)·하방(저가 바깥 접선). 매 봉 그 봉을 빼고 다시 그림(미래 정보 없음)
  이동평균선 20·40·60·120·200 (+ 비교용 50)
매수 계기(그 봉에 생긴 일, 22개)
  UB{w}  상방 추세선 위로 돌파            LS{w}  하방 추세선에 닿고(0.25ATR 안) 반등 마감 (지지 반등)
  XM{n}  종가가 n선 위로 돌파             GC{a}_{b}  a선이 b선 위로 (골든크로스 6쌍)          HH20  20봉 최고가 돌파
조건(그 봉의 상태, 32개)
  UA{w} 상방선 위 · UD{w} 상방선 내려가는 중 · LU{w} 하방선 올라가는 중 · LA{w} 하방선 위 · AM{n} n선 위 · RM{n} n선 상승 · ORD 20>60>120>200 · ORD2 20>40>60
매도(12개) × 손절(1.5ATR · 4ATR)
  XM{n}: 종가 < n선 · XL{w}: 종가 < 하방 추세선 w · DC20_60 / DC20_120: 데드크로스
숏 = 가격을 위아래로 뒤집어(상방↔하방) 같은 규칙 적용
단계: S1 계기×매도×손절 → S2 +조건 1개 → S3 +조건 2개 (각 단계 상위 30개만 다음으로)
점수 = 학습 기간(2001~2012) 3종목 합친 거래의 t값(평균R÷표준오차), 단 3종목 모두 R합 > 0 · 거래 40회 이상
검증 2013~2019 → 최종 시험 2020~ (고를 때 안 봄)
"""

from __future__ import annotations

import itertools
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import futures_engine.engine as E  # noqa: E402
from research_futures_short import mirror  # noqa: E402

TS = lambda s: int(pd.Timestamp(s, tz="UTC").timestamp())  # noqa: E731
WINS = (20, 45, 90, 180, 365)
MAS = (20, 40, 60, 120, 200)
GC_PAIRS = ((20, 40), (20, 60), (20, 120), (40, 120), (60, 200), (20, 200))
TRAIN, VAL, TEST = (0, TS("2013-01-01")), (TS("2013-01-01"), TS("2020-01-01")), (TS("2020-01-01"), TS("2100-01-01"))
TOPN = 30
OUT = ROOT / "research_out" / "tlma"


def shift(a, k=1):
    return np.r_[np.full(k, np.nan), a[:-k]]


def build(df: pd.DataFrame, wins: tuple = WINS, lines_cache: dict | None = None) -> dict:
    """wins: 추세선 길이 5개 (일봉 20·45·90·180·365 / 1시간봉은 봉 수로 바꿔 넘김). 이름은 일봉 기준 이름(20·45·90·180·365)으로 통일."""
    o, h, l, c = (df[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    n = len(c)
    pc = shift(c)
    tr = np.fmax(np.fmax(h - l, np.abs(h - pc)), np.abs(l - pc))
    atr = pd.Series(tr).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean().to_numpy()
    ma = {k: pd.Series(c).rolling(k, min_periods=k).mean().to_numpy() for k in MAS + (50,)}
    up, ups, lo, los = {}, {}, {}, {}
    for name, w in zip(WINS, wins):
        w = name if w is None else w
        up[name], ups[name], lo[name], los[name] = (np.full(n, np.nan) for _ in range(4))
        for t in range(w + 10, n):
            r = E.fit_line(h, t, w, "upper")
            if r:
                up[name][t], ups[name][t] = r[3], r[2]
            r = E.fit_line(l, t, w, "lower")
            if r:
                lo[name][t], los[name][t] = r[3], r[2]
    with np.errstate(invalid="ignore"):
        T, C, X = {}, {}, {}
        for w in WINS:
            T[f"UB{w}"] = (c > up[w]) & (pc <= shift(up[w]))
            T[f"LS{w}"] = (l <= lo[w] + 0.25 * atr) & (c > lo[w]) & (c > pc) & (los[w] > 0)
            C[f"UA{w}"] = c > up[w]
            C[f"UD{w}"] = ups[w] < 0
            C[f"LU{w}"] = los[w] > 0
            C[f"LA{w}"] = c > lo[w]
            X[f"XL{w}"] = c < lo[w]
        for k in MAS:
            T[f"XM{k}"] = (c > ma[k]) & (pc <= shift(ma[k]))
            C[f"AM{k}"] = c > ma[k]
            C[f"RM{k}"] = ma[k] > shift(ma[k], 5)
            X[f"XM{k}"] = c < ma[k]
        for a, b in GC_PAIRS:
            T[f"GC{a}_{b}"] = (ma[a] > ma[b]) & (shift(ma[a]) <= shift(ma[b]))
        hh = pd.Series(h).rolling(20, min_periods=20).max().shift(1).to_numpy()
        T["HH20"] = (c > hh) & (pc <= shift(hh))
        C["ORD"] = (ma[20] > ma[60]) & (ma[60] > ma[120]) & (ma[120] > ma[200])
        C["ORD2"] = (ma[20] > ma[40]) & (ma[40] > ma[60])
        X["DC20_60"] = ma[20] < ma[60]
        X["DC20_120"] = ma[20] < ma[120]
        X["XM50"] = c < ma[50]
    nz = lambda d: {k: np.nan_to_num(v.astype(float)).astype(bool) for k, v in d.items()}  # noqa: E731
    return dict(o=o, h=h, l=l, c=c, atr=atr, t=df["ts_utc"].to_numpy(np.int64), T=nz(T), C=nz(C), X=nz(X))


def sim(D: dict, sig: np.ndarray, ex: np.ndarray, stop_mult: float, spec: dict, cost_frac: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """롱: 신호 봉 다음 봉 시가 매수, 매도 신호 봉 다음 봉 시가 매도, 손절은 장중. 돌려주는 것: (진입 시각, R)"""
    o, l, c, atr = D["o"], D["l"], D["c"], D["atr"]
    tick = spec["tick"]
    n = len(c)
    idx = np.flatnonzero(sig[:-1] & np.isfinite(atr[:-1]))
    ts_out, r_out = [], []
    nxt = 400
    for i in idx:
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
            if ex[j] and j + 1 < n:
                xp = o[j + 1]; j += 1; break
            j += 1
        if xp is None:
            xp, j = c[-1], n - 1
        ts_out.append(D["t"][ei])
        r_out.append((xp - ep - (2 + st) * tick - (ep + xp) * cost_frac) / (1.5 * a))   # cost_frac: 주식·코인 매매 비용(한쪽 %)
        nxt = j
    return np.array(ts_out, dtype=np.int64), np.array(r_out)


def evaluate(data: dict, side: str, trig: str, conds: tuple, exit_: str, stop: float) -> dict:
    out = dict(방향=side, 계기=trig, 조건=" & ".join(conds) or "-", 매도=exit_, 손절=stop)
    allr = {"학습": [], "검증": [], "시험": []}
    for code, (spec, D) in data[side].items():
        s = D["T"][trig].copy()
        for cn in conds:
            s &= D["C"][cn]
        t, r = sim(D, s, D["X"][exit_], stop, spec)
        for nm, (a, b) in (("학습", TRAIN), ("검증", VAL), ("시험", TEST)):
            m = (t >= a) & (t < b)
            out[f"{nm}_{code}"] = r[m].sum()
            allr[nm].append(r[m])
    for nm, parts in allr.items():
        r = np.concatenate(parts) if parts else np.array([])
        out[f"{nm}_거래"] = len(r)
        out[f"{nm}_R"] = r.sum()
        out[f"{nm}_평균R"] = r.mean() if len(r) else np.nan
        out[f"{nm}_t"] = r.mean() / (r.std(ddof=1) / np.sqrt(len(r))) if len(r) > 5 and r.std() > 0 else np.nan
        cum = np.cumsum(r) if len(r) else np.zeros(1)
        out[f"{nm}_최대손실"] = float(np.max(np.maximum.accumulate(np.r_[0, cum]) - np.r_[0, cum]))
        out[f"{nm}_플러스종목"] = sum(1 for p in parts if p.sum() > 0)
    out["점수"] = out["학습_t"] if (out["학습_플러스종목"] == len(allr["학습"]) and out["학습_거래"] >= 40) else -9
    return out


def main() -> None:
    pd.set_option("display.width", 300); pd.set_option("display.max_rows", 400); pd.set_option("display.max_colwidth", 40)
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    data = {"롱": {}, "숏": {}}
    for spec in E.FUTURES:
        df = E.yahoo_history(spec["symbol"], "max", "1d").iloc[:-1].reset_index(drop=True)
        data["롱"][spec["code"]] = (spec, build(df))
        data["숏"][spec["code"]] = (spec, build(mirror(df).reset_index(drop=True)))
        print(f"{spec['code']} 추세선·선 계산 완료 {time.time() - t0:.0f}초", flush=True)
    D0 = next(iter(data["롱"].values()))[1]
    trigs, conds, exits = list(D0["T"]), list(D0["C"]), [x for x in D0["X"] if x != "XM50"]
    rows = []
    for side in ("롱", "숏"):
        s1 = [evaluate(data, side, tg, (), ex, st) for tg, ex, st in itertools.product(trigs, exits, (1.5, 4.0))]
        rows += [dict(r, 단계="S1") for r in s1]
        top = sorted(s1, key=lambda r: -r["점수"])[:TOPN]
        print(f"{side} S1 {len(s1)}개 {time.time() - t0:.0f}초", flush=True)
        s2 = []
        for r in top:
            for cn in conds:
                s2.append(evaluate(data, side, r["계기"], (cn,), r["매도"], r["손절"]))
        rows += [dict(r, 단계="S2") for r in s2]
        top2 = sorted([r for r in s2], key=lambda r: -r["점수"])
        seen, top2u = set(), []
        for r in top2:
            key = (r["계기"], r["조건"], r["매도"], r["손절"])
            if key not in seen:
                seen.add(key); top2u.append(r)
        top2u = top2u[:TOPN]
        print(f"{side} S2 {len(s2)}개 {time.time() - t0:.0f}초", flush=True)
        s3 = []
        for r in top2u:
            c1 = r["조건"]
            for cn in conds:
                if cn == c1:
                    continue
                s3.append(evaluate(data, side, r["계기"], tuple(sorted((c1, cn))), r["매도"], r["손절"]))
        rows += [dict(r, 단계="S3") for r in s3]
        print(f"{side} S3 {len(s3)}개 {time.time() - t0:.0f}초", flush=True)
        # 기준: 지금 일봉 돌파 (20봉 최고가 돌파 / 50일선 / 1.5ATR)
        rows.append(dict(evaluate(data, side, "HH20", (), "XM50", 1.5), 단계="기준(지금 일봉 돌파)"))
    R = pd.DataFrame(rows).drop_duplicates(["방향", "계기", "조건", "매도", "손절"])
    R.to_csv(OUT / "stage1_daily.csv", index=False)
    report(R)


def report(R: pd.DataFrame) -> None:
    cols = ["단계", "계기", "조건", "매도", "손절", "학습_거래", "학습_평균R", "학습_t", "학습_R", "검증_거래", "검증_평균R", "검증_t", "검증_플러스종목", "시험_거래", "시험_평균R", "시험_R", "시험_플러스종목", "시험_최대손실"]
    for side in ("롱", "숏"):
        g = R[R.방향 == side]
        print(f"\n################ {side} ################")
        base = g[g.단계.str.startswith("기준")]
        print("▶ 기준 (지금 일봉 돌파)")
        print(base[cols].round(2).to_string(index=False))
        ok = g[(g.점수 > -9)]
        print(f"▶ 학습 기준 통과(3종목 모두 플러스·40회 이상): {len(ok)}개 / {len(g)}")
        print("▶ 학습 점수(t) 상위 20 → 검증·시험")
        print(ok.sort_values("점수", ascending=False).head(20)[cols].round(2).to_string(index=False))
        v = ok[(ok.검증_플러스종목 == 3) & (ok.검증_평균R > 0)]
        v = v.assign(학습검증t=np.minimum(v.학습_t, v.검증_t))
        print(f"▶ 학습·검증 모두 3종목 플러스: {len(v)}개 — 두 기간 t의 작은 값 기준 상위 20 (시험은 이제 처음 봄)")
        print(v.sort_values("학습검증t", ascending=False).head(20)[cols + ["학습검증t"]].round(2).to_string(index=False))
        if len(v):
            print(f"   └ 이 상위 20개의 시험 기간: 평균 1회 {v.sort_values('학습검증t', ascending=False).head(20).시험_평균R.mean():+.2f}R · "
                  f"3종목 모두 플러스 {int((v.sort_values('학습검증t', ascending=False).head(20).시험_플러스종목 == 3).sum())}개 / 20")
        print("▶ 많이 쓰인 재료 (학습·검증 통과 조합에서)")
        parts = pd.Series([x for s in v.조건 for x in s.split(" & ") if x != "-"]).value_counts().head(12)
        print("   조건: " + " · ".join(f"{k} {n}" for k, n in parts.items()))
        print("   계기: " + " · ".join(f"{k} {n}" for k, n in v.계기.value_counts().head(8).items()))
        print("   매도: " + " · ".join(f"{k} {n}" for k, n in v.매도.value_counts().head(8).items()))


if __name__ == "__main__":
    main()
