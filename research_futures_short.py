"""선물 숏(매도 진입) 전략 검증 — 지금 쓰는 3개 매수 전략을 거울처럼 뒤집어서 (1시간봉, 월물 보정).

방법: 가격을 위아래로 뒤집은 차트(가격' = 상수 − 가격, 고가↔저가 교환)에 지금 엔진 그대로 적용.
  이동평균·ATR은 그대로 뒤집히므로 '뒤집은 차트에서 매수' = '원래 차트에서 숏', 손익도 정확히 숏 손익.
  - 숏 사다리: 준비 '주가<5선<40선<20선' 뒤 20선↘40선 데드크로스 → 숏, 사다리선(30→100→250) 위로 마감하면 되사기
  - 숏 120선 이탈: 120선 위 10봉 이상 있다가 내려와 3봉 버팀 → 숏, 사다리로 되사기
  - 숏 기울기: 20선 기울기 하락 전환 & 200선 아래 & 200선 하락/평평 & RSI≤50
  비상 손절 4 ATR(사다리·120선) / 1.5 ATR(기울기). 비용: 미끄러짐 1틱씩(+손절 1틱) + 수수료.
기간: 앞(2024-12~2025-11, 학습) / 뒤(2025-12~, 고를 때 안 본 기간). 마이크로 1계약 달러.
사다리선 숫자 변형도 같이 비교 (숏은 하락이 빠르니 더 짧은 선이 나을 수 있음).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import futures_engine.engine as E  # noqa: E402

SPLIT = pd.Timestamp("2025-12-01", tz="UTC").timestamp()
LINESETS = [(30, 100, 250), (20, 50, 120), (20, 40, 80), (10, 30, 60)]


def mirror(df: pd.DataFrame) -> pd.DataFrame:
    k = 2 * float(df["high"].max())
    m = df.copy()
    m["open"], m["close"] = k - df["open"], k - df["close"]
    m["high"], m["low"] = k - df["low"], k - df["high"]
    return m


def summ(tr: list[dict]) -> dict:
    if not tr:
        return dict(거래=0, 승률=np.nan, 달러=0.0, 최대손실=0.0, 앞=0.0, 뒤=0.0, 뒤거래=0, 뒤승률=np.nan, 평균R=np.nan)
    u = np.array([t["micro"] for t in tr]); t0 = np.array([t["entry_ts"] for t in tr])
    cum = np.cumsum(u)
    dd = float(np.max(np.maximum.accumulate(np.r_[0, cum]) - np.r_[0, cum]))
    b = t0 >= SPLIT
    return dict(거래=len(u), 승률=(u > 0).mean() * 100, 달러=u.sum(), 최대손실=dd, 앞=u[~b].sum(), 뒤=u[b].sum(),
                뒤거래=int(b.sum()), 뒤승률=(u[b] > 0).mean() * 100 if b.any() else np.nan, 평균R=np.mean([t["r"] for t in tr]))


def trades_of(df: pd.DataFrame, spec: dict, strat: str, lines=(30, 100, 250)) -> list[dict]:
    E.LADDER_LINES = lines
    if strat == "기울기":
        return E.run_rules(df, spec)["trades"]
    return E.run_ladder(df, spec, "gc" if strat == "사다리" else "reclaim")["trades"]


def main() -> None:
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 300)
    store = ROOT / "research_out" / "fstore"
    store.mkdir(parents=True, exist_ok=True)
    rows, daily = [], {}
    for spec in E.FUTURES:
        raw = E.yahoo_history(spec["symbol"], "730d", "60m").iloc[:-1]
        adj, _ = E.apply_rolls(raw, E.detect_rolls(spec, raw, store, []))
        up = E.indicators(adj, 3600)
        dn = E.indicators(mirror(adj), 3600)
        print(spec["name"], len(adj), "봉", flush=True)
        for strat in ("기울기", "사다리", "120선"):
            for side, df in (("롱", up), ("숏", dn)):
                sets = [(30, 100, 250)] if strat == "기울기" else LINESETS
                for ls in sets:
                    tr = trades_of(df, spec, strat, ls)
                    tag = "-" if strat == "기울기" else "-".join(map(str, ls))
                    rows.append(dict(종목=spec["code"], 전략=strat, 방향=side, 선=tag, **summ(tr)))
                    daily[(spec["code"], strat, side, tag)] = pd.Series(
                        [t["micro"] for t in tr], index=pd.to_datetime([t["exit_ts"] for t in tr], unit="s").normalize(), dtype=float
                    ).groupby(level=0).sum()
    E.LADDER_LINES = (30, 100, 250)
    D = pd.DataFrame(rows)
    D.to_csv(ROOT / "research_out" / "futures_short.csv", index=False)
    cols = ["종목", "전략", "방향", "선", "거래", "승률", "달러", "최대손실", "앞", "뒤", "뒤거래", "뒤승률", "평균R"]
    print("\n===== 지금 선(30-100-250)으로 롱 vs 숏 =====")
    base = D[D.선.isin(["-", "30-100-250"])]
    print(base[cols].round(1).to_string(index=False))
    print("\n===== 숏: 사다리선 숫자별 (3종목 합) — 앞(학습)으로 고르고 뒤로 확인 =====")
    sh = D[(D.방향 == "숏") & (D.전략 != "기울기")]
    print(sh.groupby(["전략", "선"])[["거래", "달러", "최대손실", "앞", "뒤"]].sum().round(0).to_string())
    print("\n===== 숏: 종목·전략별 최고(앞 기준) =====")
    best = sh.loc[sh.groupby(["종목", "전략"])["앞"].idxmax()]
    print(best[cols].round(1).to_string(index=False))

    # 포트폴리오: 지금 롱 3전략×3종목 vs + 숏 (같은 선) — 일별 손익으로 최대손실 계산
    def port(keys):
        s = pd.concat([daily[k] for k in keys if k in daily], axis=1).fillna(0).sum(axis=1).sort_index()
        cum = s.cumsum()
        dd = float((cum.cummax().clip(lower=0) - cum).max())
        b = s.index >= pd.Timestamp("2025-12-01")
        return dict(달러=s.sum(), 최대손실=dd, 비율=s.sum() / dd if dd else np.nan, 앞=s[~b].sum(), 뒤=s[b].sum())
    codes = [f["code"] for f in E.FUTURES]
    lk = lambda side: [(c, st, side, "-" if st == "기울기" else "30-100-250") for c in codes for st in ("기울기", "사다리", "120선")]  # noqa: E731
    print("\n===== 포트폴리오 (마이크로 1계약씩) =====")
    for name, keys in (("롱만 (지금)", lk("롱")), ("숏만", lk("숏")), ("롱+숏", lk("롱") + lk("숏")),
                       ("롱 + 숏 사다리·120선만", lk("롱") + [k for k in lk("숏") if k[1] != "기울기"])):
        p = port(keys)
        print(f"  {name:24s} 전체 ${p['달러']:>9,.0f} · 최대손실 ${p['최대손실']:>7,.0f} · 비율 {p['비율']:4.1f} · 앞 ${p['앞']:>8,.0f} · 뒤 ${p['뒤']:>8,.0f}")
    for c in codes:
        for st in ("기울기", "사다리", "120선"):
            tag = "-" if st == "기울기" else "30-100-250"
            pl, ps = port([(c, st, "롱", tag)]), port([(c, st, "숏", tag)]),
            pb = port([(c, st, "롱", tag), (c, st, "숏", tag)])
            print(f"  {c} {st:4s} 롱 ${pl['달러']:>8,.0f}(손실 ${pl['최대손실']:>6,.0f}) · 숏 ${ps['달러']:>8,.0f}(손실 ${ps['최대손실']:>6,.0f}, 뒤 ${ps['뒤']:>7,.0f}) · 합 ${pb['달러']:>8,.0f}(손실 ${pb['최대손실']:>6,.0f})")


if __name__ == "__main__":
    main()
