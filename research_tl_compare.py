"""📐 1시간봉 추세선 전략: 지금 규칙 vs 5>25>75 정배열 조합 — 같은 자료·같은 비용으로 나란히 (선물 3종목, 2024-07~)

공통 매수 바탕: 고점 3번+ 닿은 노란 하락선(좌우 12봉·최근 480봉) 위로 1시간봉 종가 돌파 → 다음 봉 시가
① 지금 규칙   : + 일봉 큰 흐름 상승(50일>200일) · 사다리 10→30→60 · 손절 4 ATR
② 새 조합     : + 정배열(5>25>75) · 사다리 25→75 · 손절 2 ATR
③ 새 조합+상승: + 정배열 & 5·25·75 모두 상승 · 사다리 25→75 · 손절 2 ATR
섞어 보기 (사는 조건 vs 파는 방식 효과 나누기)
④ 정배열로 사고 지금 방식으로 팔기  ⑤ 지금 조건으로 사고 25→75로 팔기  ⑥ 큰 흐름 상승 + 정배열 · 25→75
⑦ 큰 흐름 + 정배열로 사고 지금 방식  ⑧ 정배열+상승으로 사고 지금 방식
비용: 선물 엔진과 같음 · R = 1.5 ATR · 마이크로 1계약 달러 손익도 · 앞 절반/뒤 절반
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import futures_engine.engine as E  # noqa: E402

STORE = ROOT / "futures_out" / "futures" / "store"


def sh(a, k=1):
    return np.r_[np.full(k, np.nan), a[:-k]]


def sim(o, l, c, atr, sig, lines, stop_mult, tick, mtv, comm):
    res, i, n = [], 500, len(c)
    while i < n - 1:
        if not sig[i] or not np.isfinite(atr[i]) or atr[i] <= 0:
            i += 1; continue
        ei, ep, a = i + 1, o[i + 1], atr[i]
        stop, j, xp, hit, stage = ep - stop_mult * a, ei, None, False, 0
        while j < n:
            if l[j] <= stop:
                xp, hit = (min(o[j], stop) if j > ei else stop), True; break
            if j + 1 < n:
                st = 0
                while st + 1 < len(lines) and lines[st][j] >= lines[st + 1][j]:
                    st += 1
                stage = max(stage, st)
                if np.isfinite(lines[stage][j]) and c[j] < lines[stage][j]:
                    xp = o[j + 1]; j += 1; break
            j += 1
        if xp is None:
            xp, j = c[-1], n - 1
        ticks = (xp - ep) / tick - 2 - (1 if hit else 0)
        res.append((ei, (ticks * mtv - comm) / (1.5 * a / tick * mtv), ticks * mtv - comm, j - ei))
        i = j + 1
    return res


def main():
    pd.set_option("display.width", 250)
    rows = []
    for spec in E.FUTURES:
        safe = spec["symbol"].replace("=", "_")
        raw = pd.read_csv(STORE / "continuous" / f"{safe}_60m.csv")
        d, _ = E.apply_rolls(raw[["ts_utc", "open", "high", "low", "close", "volume"]], E.detect_rolls(spec, raw, STORE, []))
        d = d.sort_values("ts_utc").reset_index(drop=True)
        o, h, l, c = (d[x].to_numpy(float) for x in ("open", "high", "low", "close"))
        ts = d.ts_utc.to_numpy(np.int64)
        pc = sh(c)
        atr = pd.Series(np.fmax(np.fmax(h - l, abs(h - pc)), abs(l - pc))).ewm(alpha=1 / 14, adjust=False).mean().to_numpy()
        y = yf.download(spec["symbol"], start="2023-01-01", interval="1d", progress=False)
        y.columns = [x[0] if isinstance(x, tuple) else x for x in y.columns]
        d1 = pd.DataFrame({"ts_utc": y.index.tz_localize("UTC").as_unit("s").astype("int64") if y.index.tz is None else y.index.tz_convert("UTC").as_unit("s").astype("int64"),
                           "close": y.Close.to_numpy(), "complete": True})
        reg = E.regime_on_hours(d1, ts)
        cs = pd.Series(c)
        m = {w: cs.rolling(w).mean().to_numpy() for w in (5, 10, 25, 30, 60, 75)}
        dv, dt, _, _ = E.major_down_line(h, c, atr)
        with np.errstate(invalid="ignore"):
            brk = np.nan_to_num(((c > dv) & (pc <= sh(dv)) & (dt >= 3)).astype(float)).astype(bool)
            al = np.nan_to_num(((m[5] > m[25]) & (m[25] > m[75])).astype(float)).astype(bool)
            up = lambda x: np.nan_to_num((x > sh(x, 5)).astype(float)).astype(bool)  # noqa: E731
            rise = al & up(m[5]) & up(m[25]) & up(m[75])
        cur_l, new_l = [m[10], m[30], m[60]], [m[25], m[75]]
        V = {"① 지금 규칙": (brk & reg, cur_l, 4.0), "② 새: 정배열·25→75": (brk & al, new_l, 2.0),
             "③ 새: 정배열+상승·25→75": (brk & rise, new_l, 2.0), "④ 정배열로 사고 지금 방식 매도": (brk & al, cur_l, 4.0),
             "⑤ 지금 조건으로 사고 25→75 매도": (brk & reg, new_l, 2.0), "⑥ 큰 흐름+정배열·25→75": (brk & reg & al, new_l, 2.0),
             "⑦ 큰 흐름+정배열로 사고 지금 방식 매도": (brk & reg & al, cur_l, 4.0), "⑧ 정배열+상승으로 사고 지금 방식 매도": (brk & rise, cur_l, 4.0)}
        mid = ts[len(ts) // 2]
        for vn, (sig, lines, sm) in V.items():
            for ei, R, usd, bars in sim(o, l, c, atr, sig, lines, sm, spec["tick"], spec["micro_tick_value"], spec["comm_micro"]):
                rows.append(dict(방식=vn, 종목=spec["symbol"][:2], R=R, usd=usd, 보유=bars, 뒤=ts[ei] >= mid))
        print(spec["symbol"], f"{pd.to_datetime(ts[0], unit='s'):%Y-%m-%d}~", "큰 흐름 상승 비율", f"{reg.mean() * 100:.0f}%", flush=True)
    D = pd.DataFrame(rows)
    A = D.groupby("방식", sort=False).agg(거래=("R", "size"), 승률=("R", lambda x: (x > 0).mean() * 100), 평균R=("R", "mean"), 합R=("R", "sum"),
                                       마이크로_합계달러=("usd", "sum"), 평균보유봉=("보유", "mean"))
    A["앞"] = D[~D.뒤].groupby("방식").R.mean()
    A["뒤"] = D[D.뒤].groupby("방식").R.mean()
    per = D.groupby(["방식", "종목"]).R.mean().unstack()
    usd = D.groupby(["방식", "종목"]).usd.sum().unstack()
    for s in ("NQ", "GC", "CL"):
        A[f"{s}_R"] = per[s]
        A[f"{s}_$"] = usd[s]
    print(A.round(2).to_string())


if __name__ == "__main__":
    main()
