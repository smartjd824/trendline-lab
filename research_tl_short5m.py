"""노란 추세선 숏 전략 — 선물 5분봉 (2026-09~, 하락장) + 같은 규칙 1시간봉 2년 (상승장 포함) 확인.

숏 진입 (신호 봉 종가 → 다음 봉 시가)
  ① 상승선 이탈   : 주요 상승 추세선(바닥에서 높아진 저점 잇는 선) 아래로 종가 마감
  ② 되돌림 실패   : 주요 하락 추세선(노랑)까지 반등(고가 ≥ 선 − 0.2ATR)했다가 선 아래 음봉 마감
  선 강도: 닿음 2번+ / 3번+
흐름 거름망: 없음 · 역배열(20<60<120) · 큰 흐름 하락(5분봉: 1시간봉 EMA50 아래·하락 / 1시간봉: 200선 아래·하락)
청산: 노란 하락선 위로 돌파 · 20선 위 마감 · 60선 위 마감 · 2R 목표 · 3ATR 추적 · 60봉 — 손절 1.5ATR
설정: 5분봉 (k6·L288) (k12·L480) · 1시간봉 (k12·L480)
비용: 1틱씩 + 마이크로 수수료 · 성과 R · 앞/뒤 절반 (1시간봉은 ~2025-11 / 2025-12~)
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
from research_major_tl_lowtf import arrays, load, mirror_arrays  # noqa: E402

TS = lambda s: int(pd.Timestamp(s, tz="UTC").timestamp())  # noqa: E731


def shift(a, k=1):
    return np.r_[np.full(k, np.nan), a[:-k]]


def build_short(A: dict, tf: str, k: int, L: int) -> dict:
    h, l, c, o, atr = A["h"], A["l"], A["c"], A["o"], A["atr"]
    dv, dt, _, _ = E.major_down_line(h, c, atr, k, L)
    K = 2 * float(np.nanmax(h))
    uv, ut, _, _ = E.major_down_line(K - l, K - c, atr, k, L)
    uv = K - uv
    pc = shift(c)
    ma = {w: pd.Series(c).rolling(w, min_periods=w).mean().to_numpy() for w in (20, 60, 120, 200)}
    with np.errstate(invalid="ignore"):
        e1 = (c < uv) & (pc >= shift(uv))
        e2 = (h >= dv - 0.2 * atr) & (c < dv) & (c < o)
        if tf == "5분봉":
            hr = A["t"] // 3600
            hc = pd.Series(c).groupby(hr).last()
            he = hc.ewm(span=50, adjust=False).mean()
            dn = ((hc < he) & (he < he.shift(3))).shift(1)
            big = pd.Series(hr).map(dn).fillna(False).to_numpy().astype(bool)
        else:
            big = (c < ma[200]) & (ma[200] < shift(ma[200], 10))
        filt = {"없음": np.ones(len(c), bool), "역배열 20<60<120": (ma[20] < ma[60]) & (ma[60] < ma[120]), "큰 흐름 하락": big}
        exits = {"노란 하락선 돌파": (c > dv) & (pc <= shift(dv)), "20선 위 마감": c > ma[20], "60선 위 마감": c > ma[60]}
    nz = lambda x: np.nan_to_num(np.asarray(x, float)).astype(bool)  # noqa: E731
    return dict(ent={"① 상승선 이탈": (nz(e1), ut), "② 되돌림 실패": (nz(e2), dt)}, filt={k_: nz(v) for k_, v in filt.items()},
                exits={k_: nz(v) for k_, v in exits.items()})


def main() -> None:
    pd.set_option("display.width", 280); pd.set_option("display.max_rows", 300)
    rows = []
    SET = {"5분봉": [(6, 288), (12, 480)], "1시간봉": [(12, 480)]}
    for tf in ("5분봉", "1시간봉"):
        for spec in E.FUTURES:
            d = load(spec, tf)
            A = arrays(d)
            M = mirror_arrays(A)               # 숏 = 뒤집은 가격에 롱 시뮬레이터 (비용은 틱이라 그대로 맞음)
            start = int(d.ts_utc.iloc[0]) + (40 * 86400 if tf == "1시간봉" else 86400)
            split = TS("2025-12-01") if tf == "1시간봉" else start + (int(d.ts_utc.iloc[-1]) - start) // 2
            days = (int(d.ts_utc.iloc[-1]) - start) / 86400
            cost = dict(tick=spec["tick"], comm_pts=spec["comm_micro"] / spec["micro_tick_value"] * spec["tick"])
            for (k, L) in SET[tf]:
                S = build_short(A, tf, k, L)
                for (en, (sig0, touch)), mt, (fn, fm), exn in itertools.product(S["ent"].items(), (2, 3), S["filt"].items(),
                                                                                ["노란 하락선 돌파", "20선 위 마감", "60선 위 마감", "2R 목표", "3ATR 추적", "60봉"]):
                    sig = sig0 & (touch >= mt) & fm
                    ex = S["exits"].get(exn)
                    tgt = 3.0 * M["atr"] if exn == "2R 목표" else None
                    trail = 3.0 if exn == "3ATR 추적" else None
                    hold = 60 if exn == "60봉" else 10**6
                    tr = [x for x in sim(M, sig, 1.5 * M["atr"], tgt, ex, hold, trail, cost) if x[0] >= start]
                    r = np.array([x[1] for x in tr]); t = np.array([x[0] for x in tr])
                    rows.append(dict(봉=tf, 설정=f"k{k}·L{L}", 종목=spec["code"], 진입=en, 닿음=f"{mt}+", 거름망=fn, 청산=exn, 거래=len(r), 하루=len(r) / days,
                                     승률=(r > 0).mean() * 100 if len(r) else np.nan, R=r.sum(), 앞=r[t < split].sum() if len(r) else 0, 뒤=r[t >= split].sum() if len(r) else 0))
            print(tf, spec["code"], "완료", flush=True)
    D = pd.DataFrame(rows)
    D.to_csv(ROOT / "research_out" / "tl_short5m.csv", index=False)
    for tf in ("5분봉", "1시간봉"):
        g = D[D.봉 == tf]
        a = g.groupby(["설정", "진입", "닿음", "거름망", "청산"]).agg(거래=("거래", "sum"), 하루=("하루", "sum"), R=("R", "sum"), 앞=("앞", "sum"), 뒤=("뒤", "sum"),
                                                              플러스종목=("R", lambda x: int((x > 0).sum())), 승률=("승률", "mean")).reset_index()
        a["평균R"] = a.R / a.거래.replace(0, np.nan)
        a["통과"] = (a.앞 > 0) & (a.뒤 > 0) & (a.플러스종목 == 3) & (a.거래 >= 30)
        print(f"\n################ {tf} 숏 (3종목 합) — 조합 {len(a)}개 · 통과(앞·뒤·3종목 플러스, 30회+) {int(a.통과.sum())}개 · 전체 1회 평균 {a.R.sum() / a.거래.sum():+.3f}R ################")
        print("▶ 통과 조합 — 합계 R 상위 15")
        print(a[a.통과].sort_values("R", ascending=False).head(15).round(2).to_string(index=False))
        print("▶ 통과 조합 — 1회 평균 상위 10")
        print(a[a.통과].sort_values("평균R", ascending=False).head(10).round(2).to_string(index=False))
        for key in ("진입", "거름망", "청산", "닿음"):
            s = a.groupby(key).agg(평균R=("평균R", "mean"), 통과비율=("통과", "mean"))
            print(f"▶ {key}별 평균: " + " · ".join(f"{i} {r.평균R:+.2f}R(통과 {r.통과비율 * 100:.0f}%)" for i, r in s.iterrows()))


if __name__ == "__main__":
    main()
