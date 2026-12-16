"""추세선 × 이동평균선 조합 탐색 — 3·4·5단계 (2단계 research_tlma_full 결과를 이어받음).

3단계 선물 1시간봉 2년: 추세선 길이를 봉 수로 20·50·150·480·1000 (이름은 일봉과 같은 20·45·90·180·365로 통일), 이동평균 20·40·60·120·200봉
   (a) 일봉 상위 30개 조합을 그대로 옮겨 시험   (b) 1시간봉 자체 전수 탐색 (학습 ~2025-05 · 검증 2025-06~11 · 시험 2025-12~)
4단계 주식·코인: 4개 시장 모든 종목에 추세선 10개 → 일봉 상위 30개 조합을 종목별 매매로 (비용 반영) · 기간 2020~21 / 2022~23 / 2024~
5단계 깊은 조합 (선물 일봉 25년): 2단계 상위 200개에서 자주 나온 계기 8 · 조건 12 · 매도 6 → 조건 3개 조합까지
인자: python research_tlma_next.py <선물 저장소 경로> [단계 3,4,5]
"""

from __future__ import annotations

import itertools
import os
import sys
import time
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import futures_engine.engine as E  # noqa: E402
from research_tlma_search import TEST, TRAIN, VAL, build, sim  # noqa: E402

OUT = ROOT / "research_out" / "tlma"
TS = lambda s: int(pd.Timestamp(s, tz="UTC").timestamp())  # noqa: E731
G: dict = {}


def top_combos(k: int = 30) -> pd.DataFrame:
    R = pd.read_csv(OUT / "full_daily_long.csv")
    ok = R[(R.학습_플러스 == 3) & (R.검증_플러스 == 3) & (R.학습_거래 >= 30) & (R.검증_거래 >= 30)].copy()
    ok["점수"] = np.minimum(ok.학습_t, ok.검증_t)
    return ok.sort_values("점수", ascending=False).head(k).reset_index(drop=True)


def signal(D: dict, trig: str, cond: str) -> np.ndarray:
    s = D["T"][trig].copy()
    for cn in ([] if cond in ("-", "", None) else cond.split(" & ")):
        s &= D["C"][cn]
    return s


def summarize(parts: list[np.ndarray]) -> tuple:
    r = np.concatenate(parts) if parts else np.array([])
    n = len(r)
    t = r.mean() / (r.std(ddof=1) / np.sqrt(n)) if n > 5 and r.std() > 0 else np.nan
    return n, (r.mean() if n else np.nan), t, r.sum()


# ------------------------------------------------------------------ 3단계: 1시간봉
def step3(store: Path) -> None:
    P = {"학습": (0, TS("2025-06-01")), "검증": (TS("2025-06-01"), TS("2025-12-01")), "시험": (TS("2025-12-01"), TS("2100-01-01"))}
    data = {}
    for spec in E.FUTURES:
        raw = pd.read_csv(store / "continuous" / f"{spec['symbol'].replace('=', '_')}_60m.csv")
        adj, _ = E.apply_rolls(raw[["ts_utc", "open", "high", "low", "close"]], E.detect_rolls(spec, raw, store, []))
        data[spec["code"]] = (spec, build(adj.reset_index(drop=True), wins=(20, 50, 150, 480, 1000)))
    print("3단계 1시간봉 자료 준비", flush=True)
    # (a) 일봉 상위 조합을 그대로
    rows = []
    for _, r in top_combos(30).iterrows():
        rec = dict(계기=r.계기, 조건=r.조건, 매도=r.매도, 손절=r.손절, 일봉점수=r.점수, 일봉시험_평균R=r.시험_평균R)
        for nm, (a, b) in P.items():
            parts, plus = [], 0
            for code, (spec, D) in data.items():
                t, rr = sim(D, signal(D, r.계기, r.조건), D["X"][r.매도], r.손절, spec)
                m = (t >= a) & (t < b)
                parts.append(rr[m]); plus += int(rr[m].sum() > 0)
            n, avg, tt, R = summarize(parts)
            rec.update({f"{nm}_거래": n, f"{nm}_평균R": avg, f"{nm}_R": R, f"{nm}_플러스": plus})
        rows.append(rec)
    A = pd.DataFrame(rows)
    A.to_csv(OUT / "step3_transfer_1h.csv", index=False)
    print("\n################ 3단계 (a) 일봉 상위 30개 조합 → 1시간봉 ################")
    print(A.round(2).to_string(index=False))
    print(f"   1시간봉 세 기간 모두 1회 평균 플러스: {int(((A.학습_평균R > 0) & (A.검증_평균R > 0) & (A.시험_평균R > 0)).sum())}/30 · "
          f"시험 1회 평균의 평균 {A.시험_평균R.mean():+.2f}R")
    # (b) 1시간봉 전수
    global G
    G = dict(data=data, P=P)
    trigs = list(next(iter(data.values()))[1]["T"])
    rows = []
    with Pool(max(1, (os.cpu_count() or 2) - 1), initializer=_init, initargs=(G,)) as pool:
        for part in pool.imap_unordered(_work, trigs):
            rows += part
    B = pd.DataFrame(rows)
    B.to_csv(OUT / "step3_full_1h.csv", index=False)
    report_full(B, "3단계 (b) 1시간봉 전수 탐색")


def _init(g):
    global G
    G = g


def _work(trig: str, conds_pool: list | None = None, max_c: int = 2) -> list[dict]:
    data, P = G["data"], G["P"]
    D0 = next(iter(data.values()))[1]
    conds = conds_pool or list(D0["C"])
    exits = G.get("exits") or [x for x in D0["X"] if x != "XM50"]
    combos = [()] + [c for k in range(1, max_c + 1) for c in itertools.combinations(conds, k)]
    rows = []
    for cc in combos:
        sigs = {code: signal(D, trig, " & ".join(cc) or "-") for code, (spec, D) in data.items()}
        if sum(int(s.sum()) for s in sigs.values()) < 60:
            continue
        for ex, st in itertools.product(exits, (1.5, 4.0)):
            res = {nm: ([], 0) for nm in P}
            per = {nm: [] for nm in P}
            plus = {nm: 0 for nm in P}
            for code, (spec, D) in data.items():
                t, r = sim(D, sigs[code], D["X"][ex], st, spec)
                for nm, (a, b) in P.items():
                    m = (t >= a) & (t < b)
                    per[nm].append(r[m]); plus[nm] += int(r[m].sum() > 0)
            rec = dict(계기=trig, 조건=" & ".join(cc) or "-", 매도=ex, 손절=st)
            for nm in P:
                n, avg, tt, R = summarize(per[nm])
                rec.update({f"{nm}_거래": n, f"{nm}_평균R": avg, f"{nm}_t": tt, f"{nm}_R": R, f"{nm}_플러스": plus[nm]})
            rows.append(rec)
    return rows


def _work5(trig: str) -> list[dict]:
    return _work(trig, G["conds"], 3)


def report_full(B: pd.DataFrame, title: str, min_n: int = 30) -> None:
    ok = B[(B.학습_플러스 == 3) & (B.검증_플러스 == 3) & (B.학습_거래 >= min_n) & (B.검증_거래 >= min_n // 2)].copy()
    ok["점수"] = np.minimum(ok.학습_t, ok.검증_t)
    top = ok.sort_values("점수", ascending=False)
    cols = ["계기", "조건", "매도", "손절", "학습_거래", "학습_평균R", "검증_거래", "검증_평균R", "점수", "시험_거래", "시험_평균R", "시험_R", "시험_플러스"]
    print(f"\n################ {title} ################")
    print(f"전체 {len(B):,}개 · 학습·검증 모두 3종목 플러스 {len(ok):,}개")
    print(top.head(25)[cols].round(2).to_string(index=False))
    for k in (10, 30, 100):
        tk = top.head(k)
        if len(tk):
            print(f"   상위 {k}개 시험: 1회 평균 {tk.시험_평균R.mean():+.2f}R · 3종목 모두 플러스 {int((tk.시험_플러스 == 3).sum())}/{len(tk)}")
    print(f"   (비교) 전체 조합 시험 1회 평균 {B.시험_평균R.mean():+.2f}R · 통과 조합 {ok.시험_평균R.mean():+.2f}R")
    t2 = top.head(200)
    parts = pd.Series([x for s in t2.조건 for x in s.split(" & ") if x != "-"]).value_counts().head(15)
    print("   많이 쓰인 조건: " + " · ".join(f"{k} {n}" for k, n in parts.items()))
    print("   계기: " + " · ".join(f"{k} {n}" for k, n in t2.계기.value_counts().head(8).items()) + " | 매도: "
          + " · ".join(f"{k} {n}" for k, n in t2.매도.value_counts().head(8).items()))


# ------------------------------------------------------------------ 4단계: 주식·코인
def _stock_build(args):
    sym, df = args
    try:
        return sym, build(df)
    except Exception:
        return sym, None


def step4() -> None:
    from config import ASSETS
    from strategy_lab import build_indicator_map
    from backend.rotation import COST
    mk = {a["symbol"]: a["market"] for a in ASSETS}
    ind = build_indicator_map()
    jobs = []
    for sym, d in ind.items():
        if sym not in mk or len(d) < 600:
            continue
        df = pd.DataFrame({"ts_utc": pd.to_datetime(d["date"]).to_numpy().astype("datetime64[s]").astype(np.int64), "open": d["open"].to_numpy(float),
                           "high": d["high"].to_numpy(float), "low": d["low"].to_numpy(float), "close": d["close"].to_numpy(float)}).dropna().reset_index(drop=True)
        jobs.append((sym, df))
    t0 = time.time()
    built = {}
    with Pool(max(1, (os.cpu_count() or 2) - 1)) as pool:
        for sym, D in pool.imap_unordered(_stock_build, jobs, chunksize=4):
            if D is not None:
                built[sym] = D
    print(f"4단계 종목 {len(built)}개 추세선 계산 {time.time() - t0:.0f}초", flush=True)
    P = {"P1 2020~21": (TS("2020-03-01"), TS("2022-01-01")), "P2 2022~23": (TS("2022-01-01"), TS("2024-01-01")), "P3 2024~": (TS("2024-01-01"), TS("2100-01-01"))}
    combos = top_combos(30)
    combos = pd.concat([combos, pd.DataFrame([dict(계기="HH20", 조건="-", 매도="XM50", 손절=1.5, 점수=np.nan)])], ignore_index=True)
    spec0 = dict(tick=0.0)
    rows = []
    for _, r in combos.iterrows():
        for m in ("KOSPI", "KOSDAQ", "US", "CRYPTO"):
            per = {nm: [] for nm in P}
            for sym, D in built.items():
                if mk[sym] != m:
                    continue
                t, rr = sim(D, signal(D, r.계기, r.조건), D["X"][r.매도], r.손절, spec0, cost_frac=COST[m])
                for nm, (a, b) in P.items():
                    msk = (t >= a) & (t < b)
                    per[nm].append(rr[msk])
            rec = dict(조합=f"{r.계기} / {r.조건} / {r.매도} / {r.손절}", 시장=m)
            for nm in P:
                n, avg, tt, R = summarize(per[nm])
                rec.update({f"{nm}_거래": n, f"{nm}_평균R": avg})
            rows.append(rec)
    S = pd.DataFrame(rows)
    S.to_csv(OUT / "step4_stocks.csv", index=False)
    print("\n################ 4단계 주식·코인: 일봉 상위 30개 조합 (마지막 = 지금 일봉 돌파 HH20/XM50 비교) ################")
    pv = S.pivot_table(index="조합", columns="시장", values=[f"{nm}_평균R" for nm in P], sort=False)
    print(pv.round(2).to_string())
    S["세기간플러스"] = (S[[f"{nm}_평균R" for nm in P]] > 0).all(axis=1)
    cnt = S.groupby("조합", sort=False).세기간플러스.sum()
    print("\n   조합별 '세 기간 모두 1회 평균 플러스'인 시장 수 (4개 중): " + " · ".join(f"{i + 1}:{int(v)}" for i, v in enumerate(cnt.values)))
    base = S[S.조합.str.startswith("HH20")].drop_duplicates("시장").set_index("시장")
    print("   지금 일봉 돌파(같은 방식) 시장별 세 기간 1회 평균: " + " | ".join(f"{m} " + "/".join(f"{base.loc[m, f'{nm}_평균R']:+.2f}" for nm in P) for m in base.index))


# ------------------------------------------------------------------ 5단계: 깊은 조합 (선물 일봉)
def step5() -> None:
    R = pd.read_csv(OUT / "full_daily_long.csv")
    ok = R[(R.학습_플러스 == 3) & (R.검증_플러스 == 3) & (R.학습_거래 >= 30) & (R.검증_거래 >= 30)].copy()
    ok["점수"] = np.minimum(ok.학습_t, ok.검증_t)
    t2 = ok.sort_values("점수", ascending=False).head(200)
    conds = list(pd.Series([x for s in t2.조건 for x in s.split(" & ") if x != "-"]).value_counts().head(12).index)
    trigs = list(t2.계기.value_counts().head(8).index)
    exits = list(t2.매도.value_counts().head(6).index)
    print(f"5단계 재료 — 계기 {trigs} · 조건 {conds} · 매도 {exits}", flush=True)
    data = {}
    for spec in E.FUTURES:
        df = E.yahoo_history(spec["symbol"], "max", "1d").iloc[:-1].reset_index(drop=True)
        data[spec["code"]] = (spec, build(df))
    global G
    G = dict(data=data, P={"학습": TRAIN, "검증": VAL, "시험": TEST}, conds=conds, exits=exits)
    rows = []
    with Pool(max(1, (os.cpu_count() or 2) - 1), initializer=_init, initargs=(G,)) as pool:
        for part in pool.imap_unordered(_work5, trigs):
            rows += part
    B = pd.DataFrame(rows)
    B.to_csv(OUT / "step5_deep_daily.csv", index=False)
    B["조건수"] = B.조건.apply(lambda s: 0 if s == "-" else s.count("&") + 1)
    report_full(B, "5단계 깊은 조합 (조건 0~3개)")
    ok = B[(B.학습_플러스 == 3) & (B.검증_플러스 == 3) & (B.학습_거래 >= 30) & (B.검증_거래 >= 30)].copy()
    ok["점수"] = np.minimum(ok.학습_t, ok.검증_t)
    print("   조건 개수별 — 통과 수 · 점수 상위 10개 시험 1회 평균")
    for k in range(4):
        g = ok[ok.조건수 == k].sort_values("점수", ascending=False).head(10)
        print(f"     조건 {k}개: 통과 {int((ok.조건수 == k).sum())} · 상위 10 시험 {g.시험_평균R.mean():+.2f}R · 3종목 플러스 {int((g.시험_플러스 == 3).sum())}/{len(g)}")


def main() -> None:
    pd.set_option("display.width", 320); pd.set_option("display.max_rows", 300); pd.set_option("display.max_colwidth", 42)
    store = Path(sys.argv[1])
    steps = sys.argv[2].split(",") if len(sys.argv) > 2 else ["3", "4", "5"]
    if "3" in steps:
        step3(store)
    if "4" in steps:
        step4()
    if "5" in steps:
        step5()


if __name__ == "__main__":
    main()
