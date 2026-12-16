"""주요 추세선(노란 선 방식) 돌파 매매를 1분봉·5분봉에 — 선물 3종목 (+ 같은 기간 1시간봉 비교).

자료: 5분봉 2026-09-18~ (약 3개월) · 1분봉 2026-11-19~ (약 4주) · 1시간봉은 같은 기간만 잘라 비교 — 월물 보정
선: engine.major_down_line (큰 꼭지에서 낮아진 스윙 고점들을 잇는 안 깨진 하락선) / 뒤집어서 상승선
  설정(스윙 좌우 k · 최근 L봉): 5분봉 (12, 480)·(6, 288) · 1분봉 (12, 480)·(30, 1440) · 1시간봉 (12, 480)
매매 (양방향)
  롱: 하락 추세선 위로 종가 마감 → 다음 봉 시가 매수   숏: 상승 추세선 아래로 종가 마감 → 다음 봉 시가 매도 진입 (가격 뒤집어 같은 계산)
  선 강도: 닿음 2번 이상 / 3번 이상
  청산: 반대쪽 주요선 깨짐(롱=상승선 이탈) · 3ATR 따라가는 손절 · 2R 목표 · 시간(롱=60봉) — 모두 손절 1.5ATR
비용: 1틱씩 미끄러짐 + 마이크로 수수료 · 성과 R(1.5ATR) · 앞 절반 / 뒤 절반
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
from research_1m_strategies import sim  # noqa: E402

STORE = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "futures_out" / "futures" / "store"
SETS = {"5분봉": [(12, 480), (6, 288)], "1분봉": [(12, 480), (30, 1440)], "1시간봉": [(12, 480)]}


def arrays(df: pd.DataFrame) -> dict:
    o, h, l, c = (df[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    pc = np.r_[c[0], c[:-1]]
    tr = np.fmax(np.fmax(h - l, np.abs(h - pc)), np.abs(l - pc))
    atr = pd.Series(tr).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean().to_numpy()
    return dict(o=o, h=h, l=l, c=c, atr=atr, t=df["ts_utc"].to_numpy(np.int64), n=len(c))


def line_signals(A: dict, k: int, L: int):
    h, l, c, atr = A["h"], A["l"], A["c"], A["atr"]
    dv, dt, _, _ = E.major_down_line(h, c, atr, k, L)
    K = 2 * float(np.nanmax(h))
    uv, ut, _, _ = E.major_down_line(K - l, K - c, atr, k, L)
    uv = K - uv
    pc = np.r_[np.nan, c[:-1]]
    with np.errstate(invalid="ignore"):
        up = (c > dv) & (pc <= np.r_[np.nan, dv[:-1]])
        dn = (c < uv) & (pc >= np.r_[np.nan, uv[:-1]])
    nz = lambda x: np.nan_to_num(x.astype(float)).astype(bool)  # noqa: E731
    return nz(up), nz(dn), dt, ut


def mirror_arrays(A: dict) -> dict:
    K = 2 * float(np.nanmax(A["h"]))
    return dict(o=K - A["o"], h=K - A["l"], l=K - A["h"], c=K - A["c"], atr=A["atr"], t=A["t"], n=A["n"])


def load(spec: dict, tf: str) -> pd.DataFrame:
    safe = spec["symbol"].replace("=", "_")
    raw60 = pd.read_csv(STORE / "continuous" / f"{safe}_60m.csv")
    rolls = E.detect_rolls(spec, raw60, STORE, [])
    f = {"5분봉": f"{safe}_5m.csv.gz", "1분봉": f"{safe}_1m.csv.gz", "1시간봉": f"{safe}_60m.csv"}[tf]
    d = pd.read_csv(STORE / "continuous" / f)[["ts_utc", "open", "high", "low", "close"]]
    adj, _ = E.apply_rolls(d, rolls)
    return adj.sort_values("ts_utc").drop_duplicates("ts_utc").reset_index(drop=True)


def main() -> None:
    pd.set_option("display.width", 260); pd.set_option("display.max_rows", 300)
    rows = []
    t5_start = None
    for tf in ("5분봉", "1분봉", "1시간봉"):
        for spec in E.FUTURES:
            d = load(spec, tf)
            if tf == "5분봉" and t5_start is None:
                t5_start = int(d.ts_utc.iloc[0])
            if tf == "1시간봉":
                d = d[d.ts_utc >= t5_start - 600 * 3600].reset_index(drop=True)      # 같은 기간 + 선 그릴 준비 기간
            A = arrays(d)
            M = mirror_arrays(A)
            start = int(d.ts_utc.iloc[0]) + (600 * 3600 if tf == "1시간봉" else 0)
            cost = dict(tick=spec["tick"], comm_pts=spec["comm_micro"] / spec["micro_tick_value"] * spec["tick"])
            for (k, L) in SETS[tf]:
                up, dn, dt, ut = line_signals(A, k, L)
                for side, X, entry, opp, touch in (("롱", A, up, dn, dt), ("숏", M, dn, up, ut)):
                    for mt in (2, 3):
                        sig = entry & (touch >= mt)
                        for exn in ("반대선 이탈", "3ATR 추적", "2R 목표", "시간 60봉"):
                            ex = opp if exn == "반대선 이탈" else None
                            tgt = 3.0 * X["atr"] if exn == "2R 목표" else None
                            trail = 3.0 if exn == "3ATR 추적" else None
                            hold = 60 if exn == "시간 60봉" else 10**6
                            tr = [x for x in sim(X, sig, 1.5 * X["atr"], tgt, ex, hold, trail, cost) if x[0] >= start]
                            r = np.array([x[1] for x in tr]); t = np.array([x[0] for x in tr])
                            mid = start + (int(A["t"][-1]) - start) // 2
                            a, b = (t < mid), (t >= mid)
                            days = (A["t"][-1] - start) / 86400
                            rows.append(dict(봉=tf, 설정=f"k{k}·L{L}", 종목=spec["code"], 방향=side, 닿음=f"{mt}+", 청산=exn, 거래=len(r),
                                             하루=len(r) / days if days else np.nan, 승률=(r > 0).mean() * 100 if len(r) else np.nan,
                                             평균R=r.mean() if len(r) else np.nan, R=r.sum(), 앞R=r[a].sum() if len(r) else 0, 뒤R=r[b].sum() if len(r) else 0))
            print(tf, spec["code"], f"{len(d):,}봉", flush=True)
    D = pd.DataFrame(rows)
    D.to_csv(ROOT / "research_out" / "major_tl_lowtf.csv", index=False)
    agg = D.groupby(["봉", "설정", "방향", "닿음", "청산"]).agg(거래=("거래", "sum"), 하루=("하루", "sum"), R=("R", "sum"), 앞R=("앞R", "sum"), 뒤R=("뒤R", "sum"),
                                                           플러스종목=("R", lambda x: int((x > 0).sum()))).reset_index()
    agg["평균R"] = agg.R / agg.거래.replace(0, np.nan)
    for tf in ("5분봉", "1분봉", "1시간봉"):
        g = agg[agg.봉 == tf]
        print(f"\n################ {tf} (3종목 합) ################")
        print(g.sort_values("R", ascending=False).round(2).to_string(index=False))
        ok = g[(g.앞R > 0) & (g.뒤R > 0) & (g.플러스종목 == 3) & (g.거래 >= 20)]
        print(f"  ▶ 앞·뒤 모두 플러스 + 3종목 모두 플러스 (20회 이상): {len(ok)}개 / {len(g)}")
        print(f"  ▶ 전체 평균 1회 {g.R.sum() / g.거래.sum():+.3f}R · 플러스 조합 {(g.R > 0).mean() * 100:.0f}%")
    # 같은 기간 가격 흐름
    print("\n같은 기간 가격 변화 (5분봉 시작~끝):")
    for spec in E.FUTURES:
        d = load(spec, "5분봉")
        print(f"  {spec['code']} {(d.close.iloc[-1] / d.close.iloc[0] - 1) * 100:+.1f}%")


if __name__ == "__main__":
    main()
