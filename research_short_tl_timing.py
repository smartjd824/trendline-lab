"""단기 추세선 확인 매수·매도 — 1시간봉 전략 신호를 5분봉 단기 추세선으로 타이밍 조절 (선물 3종목, 5분봉 2026-09~).

대상: 엔진 1시간봉 전략(기울기·사다리·120선 회복)의 실제 거래 중 5분봉 자료 기간에 진입한 것
매수
  지금      : 신호 뒤 다음 1시간봉 시가
  단기선 확인: 신호 뒤 5분봉 종가가 '최근 24봉(2시간) 고가 바깥 접선'을 위로 뚫으면 다음 5분봉 시가 — 6시간(72봉) 안에 없으면 건너뜀
  단기선 확인(없으면 그대로): 위와 같되 6시간 안에 없으면 지금처럼 매수
매도 (매수는 '지금'과 같게)
  지금      : 전략 매도
  단기선 이탈: 5분봉 종가가 '최근 48봉(4시간) 저가 바깥 접선' 아래로 → 다음 5분봉 시가 (전략 매도가 먼저면 그것)
  이익 뒤 이탈: +1R 이상 이익이 난 뒤에만 위 규칙 적용 (이익 지키기)
손절은 모두 전략 손절(1시간봉 1.5ATR) 그대로 · 비용 1틱씩 + 수수료 · 성과 R
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import futures_engine.engine as E  # noqa: E402

STORE = Path(sys.argv[1])


def lines5(h: np.ndarray, l: np.ndarray, wu: int = 24, wl: int = 48) -> tuple[np.ndarray, np.ndarray]:
    n = len(h)
    up, lo = np.full(n, np.nan), np.full(n, np.nan)
    for t in range(max(wu, wl) + 5, n):
        r = E.fit_line(h, t, wu, "upper")
        if r:
            up[t] = r[3]
        r = E.fit_line(l, t, wl, "lower")
        if r:
            lo[t] = r[3]
    return up, lo


def main() -> None:
    pd.set_option("display.width", 250)
    rows = []
    for spec in E.FUTURES:
        safe = spec["symbol"].replace("=", "_")
        raw60 = pd.read_csv(STORE / "continuous" / f"{safe}_60m.csv")
        rolls = E.detect_rolls(spec, raw60, STORE, [])
        a60, _ = E.apply_rolls(raw60[["ts_utc", "open", "high", "low", "close", "volume"]], rolls)
        a5, _ = E.apply_rolls(pd.read_csv(STORE / "continuous" / f"{safe}_5m.csv.gz")[["ts_utc", "open", "high", "low", "close", "volume"]], rolls)
        a5 = a5.sort_values("ts_utc").reset_index(drop=True)
        df60 = E.indicators(a60, 3600)
        t5 = a5["ts_utc"].to_numpy(np.int64)
        o5, h5, l5, c5 = (a5[k].to_numpy(float) for k in ("open", "high", "low", "close"))
        up, lo = lines5(h5, l5)
        d60 = df60[df60["complete"]].reset_index(drop=True)
        t60, o60 = d60["ts_utc"].to_numpy(np.int64), d60["open"].to_numpy(float)
        atr60 = d60["atr"].to_numpy(float)
        tick, mtv, comm = spec["tick"], spec["micro_tick_value"], spec["comm_micro"]
        strat = {"기울기": E.run_rules(df60, spec)["trades"], "사다리": E.run_ladder(df60, spec, "gc")["trades"],
                 "120회복": E.run_ladder(df60, spec, "reclaim")["trades"]}
        for sn, trades in strat.items():
            for tr in trades:
                if tr["entry_ts"] < t5[60] or tr["exit_ts"] > t5[-1]:
                    continue
                ei60 = int(np.searchsorted(t60, tr["entry_ts"]))
                a = atr60[ei60 - 1]
                risk = 1.5 * a
                ep = tr["entry"]
                stop = ep - risk
                xi60 = int(np.searchsorted(t60, tr["exit_ts"]))
                xp = o60[xi60] if xi60 < len(o60) else d60["close"].iat[-1]
                x_ts = tr["exit_ts"]

                def run_exit(k0: int, entry_px: float, mode: str) -> tuple[float, bool]:
                    """5분봉 k0부터: 손절 · (선택) 단기선 이탈 · 전략 매도 시각 중 먼저."""
                    stp = entry_px - risk if mode != "base" else stop
                    best = entry_px
                    k = k0
                    while k < len(t5) and t5[k] < x_ts:
                        if l5[k] <= stp:
                            return min(o5[k], stp) if k > k0 else stp, True
                        best = max(best, h5[k])
                        armed = mode == "line" or (mode == "line_profit" and best >= entry_px + risk)
                        if armed and np.isfinite(lo[k]) and c5[k] < lo[k] and k + 1 < len(t5):
                            return o5[k + 1], False
                        k += 1
                    return xp, False

                def R(entry_px, exit_px, stopped):
                    return ((exit_px - entry_px) / tick - 2 - stopped) * tick / risk - comm / (risk / tick * mtv)

                k0 = int(np.searchsorted(t5, tr["entry_ts"]))
                base_x, base_s = run_exit(k0, ep, "base")
                rec = dict(종목=spec["code"], 전략=sn, 시각=tr["entry_ts"], 지금=R(ep, base_x, base_s))
                # 매수 타이밍
                sig5 = k0 - 1
                ent = None
                for k in range(sig5, min(sig5 + 72, len(t5) - 1)):
                    if np.isfinite(up[k]) and c5[k] > up[k] and t5[k + 1] < x_ts:
                        ent = k + 1
                        break
                if ent is not None:
                    x2, s2 = run_exit(ent, o5[ent], "base")
                    rec["단기선확인_매수"] = R(o5[ent], x2, s2)
                else:
                    rec["단기선확인_매수"] = np.nan
                rec["단기선확인_없으면그대로"] = rec["단기선확인_매수"] if ent is not None else rec["지금"]
                for mode, nm in (("line", "단기선이탈_매도"), ("line_profit", "이익뒤이탈_매도")):
                    x3, s3 = run_exit(k0, ep, mode)
                    rec[nm] = R(ep, x3, s3)
                rows.append(rec)
        print(spec["code"], "완료", flush=True)
    D = pd.DataFrame(rows)
    D.to_csv(ROOT / "research_out" / "short_tl_timing.csv", index=False)
    cols = ["지금", "단기선확인_매수", "단기선확인_없으면그대로", "단기선이탈_매도", "이익뒤이탈_매도"]
    print(f"\n거래 {len(D)}건 (5분봉 기간 {pd.to_datetime(D.시각.min(), unit='s'):%m-%d}~)")
    agg = lambda g: pd.Series({c: f"{g[c].sum():+.1f}R ({g[c].notna().sum()}건, 승률 {(g[c] > 0).mean() * 100:.0f}%)" for c in cols})  # noqa: E731
    print("\n▶ 전체"); print(agg(D).to_string())
    print("\n▶ 전략별"); print(D.groupby("전략").apply(agg).to_string())
    print("\n▶ 종목별"); print(D.groupby("종목").apply(agg).to_string())
    print(f"\n  단기선 확인 매수가 건너뛴 거래: {D.단기선확인_매수.isna().sum()}건 · 그 거래들의 '지금' 성적 {D[D.단기선확인_매수.isna()].지금.sum():+.1f}R")


if __name__ == "__main__":
    main()
