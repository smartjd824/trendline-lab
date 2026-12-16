"""추세선 × 이동평균선 조합 탐색 — 2단계: 선물 일봉 25년 롱, 조합 전부 (계기 22 × 조건 0~2개 529 × 매도 12 × 손절 2 ≈ 28만).

재료·시뮬레이션은 research_tlma_search와 같음.
고르는 기준: 학습(2001~12)·검증(2013~19) 둘 다 3종목 모두 R합 > 0, 거래 각 30회 이상 → 점수 = min(학습 t, 검증 t)
최종 시험(2020~)은 점수로 줄 세운 뒤 한 번만 확인 + 상위 10개 함께 운용(같은 비중) vs 지금 일봉 돌파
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
DATA: dict = {}


def load() -> dict:
    out = {}
    for spec in E.FUTURES:
        df = E.yahoo_history(spec["symbol"], "max", "1d").iloc[:-1].reset_index(drop=True)
        out[spec["code"]] = (spec, build(df))
    return out


def stats_of(parts):
    r = np.concatenate(parts) if parts else np.array([])
    n = len(r)
    t = r.mean() / (r.std(ddof=1) / np.sqrt(n)) if n > 5 and r.std() > 0 else np.nan
    return n, r.sum(), (r.mean() if n else np.nan), t


def work(trig: str) -> list[dict]:
    D0 = next(iter(DATA.values()))[1]
    conds = list(D0["C"])
    exits = [x for x in D0["X"] if x != "XM50"]
    combos = [()] + [(c,) for c in conds] + list(itertools.combinations(conds, 2))
    rows = []
    for cc in combos:
        sigs = {}
        for code, (spec, D) in DATA.items():
            s = D["T"][trig].copy()
            for cn in cc:
                s &= D["C"][cn]
            sigs[code] = s
        if sum(int(s.sum()) for s in sigs.values()) < 60:
            continue
        for ex, st in itertools.product(exits, (1.5, 4.0)):
            per = {"학습": [], "검증": [], "시험": []}
            plus = {"학습": 0, "검증": 0, "시험": 0}
            for code, (spec, D) in DATA.items():
                t, r = sim(D, sigs[code], D["X"][ex], st, spec)
                for nm, (a, b) in (("학습", TRAIN), ("검증", VAL), ("시험", TEST)):
                    m = (t >= a) & (t < b)
                    per[nm].append(r[m])
                    plus[nm] += int(r[m].sum() > 0)
            rec = dict(계기=trig, 조건=" & ".join(cc) or "-", 매도=ex, 손절=st)
            for nm in per:
                n, R, avg, tt = stats_of(per[nm])
                rec.update({f"{nm}_거래": n, f"{nm}_R": R, f"{nm}_평균R": avg, f"{nm}_t": tt, f"{nm}_플러스": plus[nm]})
            rec["시험_r"] = np.concatenate(per["시험"]).tolist() if rec["학습_플러스"] == 3 and rec["검증_플러스"] == 3 else None
            rows.append(rec)
    return rows


def init(data):
    global DATA
    DATA = data


def main() -> None:
    pd.set_option("display.width", 300); pd.set_option("display.max_rows", 200); pd.set_option("display.max_colwidth", 30)
    t0 = time.time()
    data = load()
    D0 = next(iter(data.values()))[1]
    trigs = list(D0["T"])
    print(f"자료 준비 {time.time() - t0:.0f}초 · 계기 {len(trigs)}개 병렬 {os.cpu_count()}개", flush=True)
    rows = []
    with Pool(processes=max(1, (os.cpu_count() or 2) - 1), initializer=init, initargs=(data,)) as pool:
        for i, part in enumerate(pool.imap_unordered(work, trigs)):
            rows += part
            print(f"  {i + 1}/{len(trigs)} 계기 완료 · 누적 {len(rows):,}개 · {time.time() - t0:.0f}초", flush=True)
    R = pd.DataFrame(rows)
    R.drop(columns=["시험_r"]).to_csv(OUT / "full_daily_long.csv", index=False)
    init(data)
    report(R, data)


def report(R: pd.DataFrame, data: dict) -> None:
    print(f"\n전체 조합 {len(R):,}개")
    ok = R[(R.학습_플러스 == 3) & (R.검증_플러스 == 3) & (R.학습_거래 >= 30) & (R.검증_거래 >= 30)].copy()
    ok["점수"] = np.minimum(ok.학습_t, ok.검증_t)
    print(f"학습·검증 모두 3종목 플러스 (각 30회 이상): {len(ok):,}개 ({len(ok) / len(R) * 100:.1f}%)")
    base = R[(R.계기 == "HH20") & (R.조건 == "-") & (R.매도 == "XM40") & (R.손절 == 1.5)]
    cols = ["계기", "조건", "매도", "손절", "학습_거래", "학습_평균R", "학습_t", "검증_거래", "검증_평균R", "검증_t", "점수", "시험_거래", "시험_평균R", "시험_R", "시험_플러스"]
    top = ok.sort_values("점수", ascending=False)
    print("\n▶ 점수(학습·검증 중 낮은 t) 상위 30 → 시험(2020~)")
    print(top.head(30)[cols].round(2).to_string(index=False))
    for k in (10, 30, 100):
        tk = top.head(k)
        print(f"   상위 {k}개 시험: 1회 평균 {tk.시험_평균R.mean():+.2f}R · 3종목 모두 플러스 {int((tk.시험_플러스 == 3).sum())}/{k} · R합 평균 {tk.시험_R.mean():+.1f}")
    print(f"   (비교) 학습·검증 통과 전체 {len(ok):,}개 시험 1회 평균 {ok.시험_평균R.mean():+.2f}R · 전체 조합 {R.시험_평균R.mean():+.2f}R")
    # 기준: 지금 일봉 돌파 (HH20/50일선) — full 탐색엔 50일선 매도가 없어 따로
    from research_tlma_search import sim as s_
    bt = []
    for code, (spec, D) in data.items():
        t, r = s_(D, D["T"]["HH20"], D["X"]["XM50"], 1.5, spec)
        bt.append(r[(t >= TEST[0])])
    b = np.concatenate(bt)
    cum = np.cumsum(b)
    print(f"\n▶ 기준 지금 일봉 돌파 (20일 최고가 / 50일선 / 1.5ATR) 시험: {len(b)}회 · 1회 {b.mean():+.2f}R · R합 {b.sum():+.1f} · 최대손실 {np.max(np.maximum.accumulate(np.r_[0, cum]) - np.r_[0, cum]):.1f}R")
    # 상위 10개 함께 운용 (각 조합 1/10 비중, 날짜순 합침)
    ens = []
    for _, r in top.head(10).iterrows():
        for code, (spec, D) in data.items():
            s = D["T"][r.계기].copy()
            for cn in ([] if r.조건 == "-" else r.조건.split(" & ")):
                s &= D["C"][cn]
            t, rr = s_(D, s, D["X"][r.매도], r.손절, spec)
            m = t >= TEST[0]
            ens += list(zip(t[m], rr[m] / 10))
    ens.sort()
    e = np.array([x[1] for x in ens])
    cum = np.cumsum(e)
    print(f"▶ 상위 10개 함께 운용(각 1/10) 시험: R합 {e.sum():+.1f} (1개 운용 단위) · 최대손실 {np.max(np.maximum.accumulate(np.r_[0, cum]) - np.r_[0, cum]):.1f}R")
    print("\n▶ 많이 쓰인 재료 (점수 상위 200)")
    t2 = top.head(200)
    parts = pd.Series([x for s in t2.조건 for x in s.split(" & ") if x != "-"]).value_counts().head(15)
    print("   조건: " + " · ".join(f"{k} {n}" for k, n in parts.items()))
    print("   계기: " + " · ".join(f"{k} {n}" for k, n in t2.계기.value_counts().head(10).items()))
    print("   매도: " + " · ".join(f"{k} {n}" for k, n in t2.매도.value_counts().head(10).items()))
    print("   손절: " + " · ".join(f"{k} {n}" for k, n in t2.손절.value_counts().items()))


if __name__ == "__main__":
    main()
