"""주식 대표 10개 — 정배열 전략(5>60>40 → 5>40>60 + 200선 위 + MACD 0선·시그널 위)이 유효한지 · 노란 선과 합치면 좋은지
종목: 애플 · MS · 엔비디아 · 아마존 · 구글 / 삼성전자 · SK하이닉스 · 현대차 · NAVER · 셀트리온
봉: 일봉(2012~, 앞 2012~18 / 뒤 2019~) · 4시간봉(야후 1시간봉 2년을 하루 안에서 4개씩 묶음, 앞/뒤 절반)
장세: 시장 지수(S&P500 · 코스피) 일봉 종가 > 50일선 (전날 기준) → 위면 사다리(손4), 아래면 +2ATR 1/3+본전(손3)
매수 조합: 정배열 / 정배열+노란 선 돌파(최근 N봉) / 정배열+노란 선 위 / 노란 선 돌파(3번+)+200+MACD / 둘 중 하나
비용: 미국 한쪽 0.1% · 한국 0.25% · 최대 240봉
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
from research_coin_combo_1h import comp, mdd  # noqa: E402
from research_coin_improve import daily_flags  # noqa: E402

STOCKS = {"AAPL": "애플", "MSFT": "MS", "NVDA": "엔비디아", "AMZN": "아마존", "GOOGL": "구글",
          "005930.KS": "삼성전자", "000660.KS": "SK하이닉스", "005380.KS": "현대차", "035420.KS": "NAVER", "068270.KS": "셀트리온"}
INDEX = {"US": "^GSPC", "KR": "^KS11"}
LADX, FOURX = (4.0, None, 0, False), (3.0, 2.0, 1 / 3, True)


def sh(a, k=1):
    return np.r_[np.full(k, np.nan), a[:-k]]


def sim(o, h, l, c, atr, lad, sig, stop_m, tp_m, frac, be, cost, warm):
    out, i, n = [], warm, len(c)
    while i < n - 1:
        if not sig[i] or not np.isfinite(atr[i]) or atr[i] <= 0:
            i += 1; continue
        ei, ep, a = i + 1, o[i + 1], atr[i]
        stop, tp = ep - stop_m * a, (ep + tp_m * a if tp_m else None)
        parts, left, stage, j = [], 1.0, 0, ei
        while j < n and left > 0:
            if l[j] <= stop:
                parts.append((left, min(o[j], stop) if j > ei else stop)); left = 0; break
            if tp is not None and h[j] >= tp:
                parts.append((frac, max(o[j], tp) if j > ei else tp)); left -= frac; tp = None
                if be:
                    stop = max(stop, ep)
            if j + 1 < n:
                st = 0
                while st + 1 < 3 and lad[st][j] >= lad[st + 1][j]:
                    st += 1
                stage = max(stage, st)
                if (np.isfinite(lad[stage][j]) and c[j] < lad[stage][j]) or j - ei + 1 >= 240:
                    parts.append((left, o[j + 1])); left = 0; j += 1; break
            j += 1
        if left > 0:
            parts.append((left, c[-1])); j = n - 1
        out.append((ei, (sum(w * (px / ep - 1) for w, px in parts) - 2 * cost) * 100))
        i = j + 1
    return out


def frame(y):
    y.columns = [q[0] if isinstance(q, tuple) else q for q in y.columns]
    y = y.dropna(subset=["Open", "High", "Low", "Close"])
    idx = y.index.tz_convert("UTC") if y.index.tz is not None else y.index.tz_localize("UTC")
    return pd.DataFrame({"ts": idx.as_unit("s").astype("int64"), "open": y.Open.to_numpy(float), "high": y.High.to_numpy(float),
                         "low": y.Low.to_numpy(float), "close": y.Close.to_numpy(float)}, index=idx)


def to4h(h1):
    day = h1.index.tz_convert("Asia/Seoul").date if h1.index.tz is not None else h1.index.date
    k = pd.Series(range(len(h1)), index=h1.index).groupby(day).cumcount().to_numpy() // 4
    g = h1.assign(_d=day, _k=k).groupby(["_d", "_k"], sort=False)
    return pd.DataFrame({"ts": g.ts.first().to_numpy(), "open": g.open.first().to_numpy(), "high": g.high.max().to_numpy(),
                         "low": g.low.min().to_numpy(), "close": g.close.last().to_numpy()})


def strat(d, idx_close, cost, kL, warm, split, tz_h):
    o, h, l, c = (d[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    t = d.ts.to_numpy(np.int64)
    pc = sh(c)
    atr = pd.Series(np.fmax(np.fmax(h - l, np.abs(h - pc)), np.abs(l - pc))).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean().to_numpy()
    cs = pd.Series(c)
    m = {w: cs.rolling(w).mean().to_numpy() for w in (5, 10, 30, 40, 60, 200)}
    macd = (cs.ewm(span=12, adjust=False).mean() - cs.ewm(span=26, adjust=False).mean()).to_numpy()
    sg = pd.Series(macd).ewm(span=9, adjust=False).mean().to_numpy()
    dv, dt, _, _ = E.major_down_line(h, c, atr, *kL)
    nz = lambda x: np.nan_to_num(np.asarray(x, float)).astype(bool)  # noqa: E731
    with np.errstate(invalid="ignore"):
        ready = (m[5] > m[60]) & (m[60] > m[40])
        ev = nz((m[5] > m[40]) & (m[40] > m[60]) & sh(ready.astype(float)).astype(bool))
        filt = nz((c > m[200]) & (macd > 0) & (macd > sg))
        ybrk = nz((c > dv) & (pc <= sh(dv)) & (dt >= 3))
        ybrk2 = nz((c > dv) & (pc <= sh(dv)) & (dt >= 2))
        recent = pd.Series(ybrk2.astype(float)).rolling(20, min_periods=1).max().to_numpy() > 0
        above = nz(c > dv) | ~np.isfinite(dv)
    reg = (idx_close > idx_close.rolling(50).mean()).shift(1)                      # 전날까지 끝난 지수 일봉
    local_day = pd.DatetimeIndex(pd.to_datetime(t + tz_h * 3600, unit="s")).normalize()
    up = reg.reindex(local_day, method="ffill").fillna(False).to_numpy(bool)
    ENT = {"정배열": ev & filt, "정배열+최근 노란 선 돌파": ev & filt & recent, "정배열+노란 선 위(위에 막는 선 없음)": ev & filt & above,
           "노란 선 돌파(3번+)+200+MACD": ybrk & filt, "둘 중 하나": (ev | ybrk) & filt}
    lad = [m[10], m[30], m[60]]
    rows = []
    for en, es in ENT.items():
        for xn, parts in {"장세 바꾸기": [(es & up, LADX), (es & ~up, FOURX)], "사다리": [(es, LADX)], "1/3+본전": [(es, FOURX)]}.items():
            for s_, X in parts:
                for ei, pct in sim(o, h, l, c, atr, lad, s_, *X, cost, warm):
                    rows.append(dict(매수=en, 매도=xn, ts=int(t[ei]), pct=pct, 뒤=t[ei] >= split))
    i0 = warm
    i_split = np.searchsorted(t, split)
    hold = dict(앞=(c[i_split - 1] / c[i0] - 1) * 100 if i_split > i0 else np.nan, 뒤=(c[-1] / c[i_split] - 1) * 100,
                낙폭=float((c[i0:] / np.maximum.accumulate(c[i0:]) - 1).min() * 100))
    return rows, hold


def main():
    pd.set_option("display.width", 260); pd.set_option("display.max_rows", 200)
    idx = {}
    for mk, sym in INDEX.items():
        y = yf.download(sym, start="2010-01-01", interval="1d", progress=False, auto_adjust=True)
        y.columns = [q[0] if isinstance(q, tuple) else q for q in y.columns]
        y = y.dropna(subset=["Close"])
        ix = y.index.tz_localize(None) if y.index.tz is not None else y.index
        idx[mk] = pd.Series(y.Close.to_numpy(float), index=ix.normalize())
    allrows, holds = [], {}
    for sym, nm in STOCKS.items():
        mk = "KR" if sym.endswith(".KS") else "US"
        cost = 0.0025 if mk == "KR" else 0.001
        dd = frame(yf.download(sym, start="2010-01-01", interval="1d", progress=False, auto_adjust=True)).reset_index(drop=True)
        tz_h = 9 if mk == "KR" else -5
        rows, hold = strat(dd, idx[mk], cost, (5, 250), 260, pd.Timestamp("2019-01-01").timestamp(), tz_h)
        allrows += [dict(r, 봉="일봉", 종목=nm) for r in rows]; holds[("일봉", nm)] = hold
        h1 = frame(yf.download(sym, period="730d", interval="1h", progress=False, auto_adjust=True))
        d4 = to4h(h1)
        rows, hold = strat(d4, idx[mk], cost, (12, 480), 300, int(d4.ts.iloc[300 + (len(d4) - 300) // 2]), tz_h)
        allrows += [dict(r, 봉="4시간봉", 종목=nm) for r in rows]; holds[("4시간봉", nm)] = hold
        print(nm, f"일봉 {len(dd)} · 4시간봉 {len(d4)}", flush=True)
    D = pd.DataFrame(allrows)
    D.to_csv(ROOT / "research_out" / "stock_ma_cross.csv", index=False)
    for tf in ("일봉", "4시간봉"):
        g0 = D[D.봉 == tf]
        H = pd.DataFrame({k[1]: v for k, v in holds.items() if k[0] == tf}).T
        print(f"\n################ {tf} — 그냥 보유 종목 평균: 앞 {H.앞.mean():+.0f}% · 뒤 {H.뒤.mean():+.0f}% · 최대 낙폭 {H.낙폭.mean():.0f}%")
        out = []
        for (en, xn), g in g0.groupby(["매수", "매도"], sort=False):
            per_all = [comp(g[g.종목 == s].sort_values("ts").pct) for s in STOCKS.values()]
            per_f = [comp(g[(g.종목 == s) & ~g.뒤].sort_values("ts").pct) for s in STOCKS.values()]
            per_b = [comp(g[(g.종목 == s) & g.뒤].sort_values("ts").pct) for s in STOCKS.values()]
            out.append(dict(매수=en, 매도=xn, 거래=len(g), 승률=(g.pct > 0).mean() * 100, 평균1회=g.pct.mean(),
                            앞_종목평균=np.mean(per_f), 뒤_종목평균=np.mean(per_b), 전체_종목평균=np.mean(per_all),
                            플러스종목=sum(x > 0 for x in per_all), 앞뒤모두플러스=sum((a > 0) and (b > 0) for a, b in zip(per_f, per_b)),
                            낙폭=np.mean([mdd(g[g.종목 == s].sort_values("ts").pct) for s in STOCKS.values()])))
        R = pd.DataFrame(out).sort_values("전체_종목평균", ascending=False)
        print(R.round(1).to_string(index=False))
        best = R.iloc[0]
        g = g0[(g0.매수 == best.매수) & (g0.매도 == best.매도)]
        print(f"  ▷ 가장 좋은 조합 [{best.매수} · {best.매도}] 종목별 (전략 % / 그냥 보유 %):  " +
              " · ".join(f"{s} {comp(g[g.종목 == s].sort_values('ts').pct):+.0f}/{(1 + holds[(tf, s)]['앞'] / 100) * (1 + holds[(tf, s)]['뒤'] / 100) * 100 - 100:+.0f}" for s in STOCKS.values()))


if __name__ == "__main__":
    main()
