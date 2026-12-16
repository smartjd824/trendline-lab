"""5분봉 최적 조합 탐색 — 코인 상위 5개 (바이낸스 1분봉 12개월 → 5분봉) · 선물 3종목(5분봉 3개월)은 확인용.

재료 (research_tlma_search와 같음, 봉 수만 5분봉에 맞춤)
  추세선 10개 = 길이 24·48·144·288·576봉(2시간·4시간·12시간·1일·2일) × 상·하방  ※ 이름은 20·45·90·180·365로 통일
  이동평균 20·40·60·120·200봉 · + 조건 H1UP = 직전 완성 1시간봉 종가 > 1시간 EMA50 & EMA50 상승
조합: 계기 22 × 조건(없음·1개) × 매도 12 × 손절(1.5·4 ATR) · 롱
비용: 한쪽 0.04% (선물 거래소) — 상위 조합은 0.1%(현물)로도 확인
기간: 학습 2025-12~2026-05 · 검증 2026-06~08 · 시험 2026-09~11 (고를 때 안 봄)
고르기: 학습·검증 모두 5종목 R합 > 0 · 각 30회 이상 → 점수 = min(학습 t, 검증 t)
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
from research_tlma_search import build, sim  # noqa: E402

COINS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "BNBUSDT"]
WINS5 = (24, 48, 144, 288, 576)
TS = lambda s: int(pd.Timestamp(s, tz="UTC").timestamp())  # noqa: E731
ERA = os.environ.get("ERA", "recent")   # recent = 2025-12~2026-11 · old = 2023-01~2025-11 (2026 하락기 제외)
if ERA == "old":
    RANGE = (TS("2023-01-01"), TS("2025-12-01"))
    P = {"학습": (0, TS("2024-07-01")), "검증": (TS("2024-07-01"), TS("2025-04-01")), "시험": (TS("2025-04-01"), 10**12)}
else:
    RANGE = (TS("2025-12-01"), 10**12)
    P = {"학습": (0, TS("2026-06-01")), "검증": (TS("2026-06-01"), TS("2026-09-01")), "시험": (TS("2026-09-01"), 10**12)}
COST = 0.0004
OUT = ROOT / "research_out" / "m5"
G: dict = {}


def to5(d: pd.DataFrame) -> pd.DataFrame:
    g = d.assign(k=(d["ts_utc"] // 300) * 300).groupby("k")
    return pd.DataFrame({"ts_utc": g["ts_utc"].first().index.astype(np.int64), "open": g["open"].first().to_numpy(), "high": g["high"].max().to_numpy(),
                         "low": g["low"].min().to_numpy(), "close": g["close"].last().to_numpy()}).reset_index(drop=True)


def add_h1(D: dict) -> None:
    t, c = D["t"], D["c"]
    hr = t // 3600
    hc = pd.Series(c).groupby(hr).last()
    he = hc.ewm(span=50, adjust=False).mean()
    up = ((hc > he) & (he > he.shift(3))).shift(1)
    D["C"]["H1UP"] = pd.Series(hr).map(up).fillna(False).to_numpy().astype(bool)


def build_coin(sym: str):
    from research_1m_strategies import load_coin
    d1 = load_coin(sym)
    d5 = to5(d1[(d1.ts_utc >= RANGE[0]) & (d1.ts_utc < RANGE[1])].reset_index(drop=True))
    D = build(d5, wins=WINS5)
    add_h1(D)
    return sym.replace("USDT", ""), D


def _init(g):
    global G
    G = g


def stats(parts):
    r = np.concatenate(parts) if parts else np.array([])
    n = len(r)
    t = r.mean() / (r.std(ddof=1) / np.sqrt(n)) if n > 5 and r.std() > 0 else np.nan
    return n, (r.mean() if n else np.nan), t, r.sum()


def work(trig: str) -> list[dict]:
    data = G["data"]
    D0 = next(iter(data.values()))
    conds = list(D0["C"])
    exits = [x for x in D0["X"] if x != "XM50"]
    spec = dict(tick=0.0)
    rows = []
    for cc in [()] + [(c,) for c in conds]:
        sigs = {}
        for k, D in data.items():
            s = D["T"][trig].copy()
            for cn in cc:
                s &= D["C"][cn]
            sigs[k] = s
        if sum(int(s.sum()) for s in sigs.values()) < 100:
            continue
        for ex, st in itertools.product(exits, (1.5, 4.0)):
            per = {nm: [] for nm in P}
            plus = {nm: 0 for nm in P}
            for k, D in data.items():
                t, r = sim(D, sigs[k], D["X"][ex], st, spec, cost_frac=COST)
                for nm, (a, b) in P.items():
                    m = (t >= a) & (t < b)
                    per[nm].append(r[m]); plus[nm] += int(r[m].sum() > 0)
            rec = dict(계기=trig, 조건=" & ".join(cc) or "-", 매도=ex, 손절=st)
            for nm in P:
                n, avg, tt, R = stats(per[nm])
                rec.update({f"{nm}_거래": n, f"{nm}_평균R": avg, f"{nm}_t": tt, f"{nm}_R": R, f"{nm}_플러스": plus[nm]})
            rows.append(rec)
    return rows


def main() -> None:
    pd.set_option("display.width", 300); pd.set_option("display.max_rows", 200); pd.set_option("display.max_colwidth", 30)
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with Pool(min(5, os.cpu_count() or 2)) as pool:
        data = dict(pool.map(build_coin, COINS))
    print(f"코인 5분봉 추세선 계산 {time.time() - t0:.0f}초 · 봉 수 {len(next(iter(data.values()))['c']):,}", flush=True)
    trigs = list(next(iter(data.values()))["T"])
    rows = []
    with Pool(max(1, (os.cpu_count() or 2) - 1), initializer=_init, initargs=({"data": data},)) as pool:
        for i, part in enumerate(pool.imap_unordered(work, trigs)):
            rows += part
            print(f"  {i + 1}/{len(trigs)} 계기 · 누적 {len(rows):,} · {time.time() - t0:.0f}초", flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(OUT / f"coin5m_full_{ERA}.csv", index=False)
    report(R, data)


def report(R: pd.DataFrame, data: dict) -> None:
    ok = R[(R.학습_플러스 == 5) & (R.검증_플러스 == 5) & (R.학습_거래 >= 30) & (R.검증_거래 >= 30)].copy()
    ok["점수"] = np.minimum(ok.학습_t, ok.검증_t)
    top = ok.sort_values("점수", ascending=False)
    cols = ["계기", "조건", "매도", "손절", "학습_거래", "학습_평균R", "검증_거래", "검증_평균R", "점수", "시험_거래", "시험_평균R", "시험_R", "시험_플러스"]
    print(f"\n전체 {len(R):,}개 · 학습 5종목 모두 플러스 {int((R.학습_플러스 == 5).sum())} · 학습·검증 모두 5종목 플러스 {len(ok)}개")
    print(f"전체 조합 시험 1회 평균 {R.시험_평균R.mean():+.3f}R · 시험 플러스 비율 {(R.시험_R > 0).mean() * 100:.0f}%")
    if len(ok):
        print(top.head(25)[cols].round(3).to_string(index=False))
        for k in (5, 10, 30):
            tk = top.head(k)
            print(f"   상위 {k}개 시험: 1회 평균 {tk.시험_평균R.mean():+.3f}R · 5종목 모두 플러스 {int((tk.시험_플러스 == 5).sum())}/{len(tk)} · R합 평균 {tk.시험_R.mean():+.1f}")
        # 상위 10개 현물 비용(0.1%)으로 다시
        print("\n▶ 상위 10개를 현물 비용(한쪽 0.1%)으로 다시 계산 — 시험 기간")
        for _, r in top.head(10).iterrows():
            tot, n = 0.0, 0
            for k, D in data.items():
                s = D["T"][r.계기].copy()
                for cn in ([] if r.조건 == "-" else r.조건.split(" & ")):
                    s &= D["C"][cn]
                t, rr = sim(D, s, D["X"][r.매도], r.손절, dict(tick=0.0), cost_frac=0.001)
                m = t >= P["시험"][0]
                tot += rr[m].sum(); n += int(m.sum())
            print(f"   {r.계기} / {r.조건} / {r.매도} / {r.손절}: 0.04% {r.시험_R:+.1f}R → 0.1% {tot:+.1f}R ({n}회)")
    else:
        print("   학습·검증을 모두 통과한 조합 없음")
    print("\n▶ 학습 5종목 모두 플러스 조합 중 학습 t 상위 10 → 검증·시험 (참고)")
    print(R[R.학습_플러스 == 5].sort_values("학습_t", ascending=False).head(10)[cols[:4] + ["학습_평균R", "검증_평균R", "검증_플러스", "시험_평균R", "시험_플러스"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
