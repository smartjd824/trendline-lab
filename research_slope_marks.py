"""60선 상승 전환 ⭐ 표시가 지금 알림에서도 통하는지
1) 주식 📈📐 1시간봉 노란 선 알림 (59종목 2년): 신호 시점 '전날까지 끝난 일봉'의 60선 상승 전환(5일 기울기 + & 20일 안에 −였음)
2) 코인 📊 4시간봉 정배열 (BTC·XRP 2018~): 4시간봉 60선 전환 / 일봉 60선 전환
3) 선물 📐 일봉 추세선 (3종목 2000~, 엔진과 같은 매도: 일봉 연노랑 상승선 이탈 · 손절 1.5ATR): 일봉 60선 전환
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
from research_stock_ma_cross import sim as ssim, sh, LADX  # noqa: E402
from research_rsi_div import sim as dsim, atr_of  # noqa: E402
from research_coin_combo_1h import comp  # noqa: E402

FOURX = (3.0, 2.0, 1 / 3, True)


def roll(x, n):
    return pd.Series(np.asarray(x, float)).rolling(n, min_periods=1).max().to_numpy() > 0


def turn60(c):
    m60 = pd.Series(c).rolling(60).mean().to_numpy()
    s60 = (m60 / sh(m60, 5) - 1) * 100
    with np.errstate(invalid="ignore"):
        return np.nan_to_num((s60 > 0).astype(float)).astype(bool) & roll(np.nan_to_num((s60 < 0).astype(float)).astype(bool), 20)


def split(name, D, key="flag"):
    out = []
    for f in (True, False):
        g = D[D[key] == f]
        rec = dict(구분=("⭐ 60선 상승 전환" if f else "나머지"), 거래=len(g), 승률=(g.pct > 0).mean() * 100 if len(g) else np.nan, 평균1회=g.pct.mean())
        for p, gg in g.groupby("기간"):
            rec[p] = gg.pct.mean()
        out.append(rec)
    print(f"\n▶ {name}"); print(pd.DataFrame(out).round(2).to_string(index=False))


def stocks():
    from futures_engine import stock_tl_engine as S
    syms = [s for s, _ in S.US + S.KR]
    H = yf.download(syms, period="730d", interval="1h", group_by="ticker", auto_adjust=True, progress=False, threads=True)
    Dd = yf.download(syms, period="5y", interval="1d", group_by="ticker", auto_adjust=True, progress=False, threads=True)
    rows = []
    for s in syms:
        try:
            h1, d1 = S._flat(H, s), S._flat(Dd, s)
        except Exception:  # noqa: BLE001
            continue
        if len(h1) < 1500 or len(d1) < 300:
            continue
        mk = "KR" if s.endswith(".KS") else "US"
        o, h, l, c = (h1[k].to_numpy(float) for k in ("Open", "High", "Low", "Close"))
        t = h1.index.tz_convert("UTC").as_unit("s").astype("int64").to_numpy()
        pc = sh(c)
        atr = atr_of(h, l, c)
        dv, dt, _, _ = E.major_down_line(h, c, atr)
        cs = pd.Series(c)
        m = {w: cs.rolling(w).mean().to_numpy() for w in (5, 10, 25, 30, 60, 75)}
        di = (d1.index.tz_localize(None) if d1.index.tz is not None else d1.index).normalize()
        dc = pd.Series(d1.Close.to_numpy(float), index=di)
        regd = (dc.rolling(50).mean() > dc.rolling(200).mean()).shift(1)
        t60d = pd.Series(turn60(dc.to_numpy()), index=di).shift(1)
        day = pd.DatetimeIndex(pd.to_datetime(t + (9 * 3600 if mk == "KR" else -5 * 3600), unit="s")).normalize()
        reg = regd.reindex(day, method="ffill").fillna(False).to_numpy(bool)
        f60 = t60d.reindex(day, method="ffill").fillna(False).to_numpy(bool)
        with np.errstate(invalid="ignore"):
            buy = np.nan_to_num(((c > dv) & (pc <= sh(dv)) & (dt >= 3) & (m[5] > m[25]) & (m[25] > m[75])).astype(float)).astype(bool) & reg
        mid = t[len(t) // 2]
        for ei, pct in ssim(o, h, l, c, atr, [m[10], m[30], m[60]], buy, *LADX, S.COST[mk], 500):
            rows.append(dict(pct=pct, flag=bool(f60[ei - 1]), 기간="앞 1년" if t[ei] < mid else "뒤 1년", 시장=mk))
    D = pd.DataFrame(rows)
    split("주식 📈📐 1시간봉 노란 선 (59종목 2년) — 일봉 60선 상승 전환", D)
    for mk, g in D.groupby("시장"):
        print(f"   {mk}: ⭐ {g[g.flag].pct.mean():+.2f}% ({int(g.flag.sum())}번) vs 나머지 {g[~g.flag].pct.mean():+.2f}%")


def coins():
    from research_delta import fetch, to4h
    from research_coin_improve import daily_flags
    rows = []
    btc1 = fetch("BTCUSDT").set_index("ts_utc").close
    for s in ("BTC", "XRP"):
        r1 = fetch(s + "USDT")
        d = to4h(r1)
        o, h, l, c = (d[k].to_numpy(float) for k in ("open", "high", "low", "close"))
        t = d.ts_utc.to_numpy(np.int64)
        cs = pd.Series(c)
        m = {w: cs.rolling(w).mean().to_numpy() for w in (5, 10, 30, 40, 60, 200)}
        macd = (cs.ewm(span=12, adjust=False).mean() - cs.ewm(span=26, adjust=False).mean()).to_numpy()
        sg = pd.Series(macd).ewm(span=9, adjust=False).mean().to_numpy()
        with np.errstate(invalid="ignore"):
            ready = (m[5] > m[60]) & (m[60] > m[40])
            sig = np.nan_to_num(((m[5] > m[40]) & (m[40] > m[60]) & sh(ready.astype(float)).astype(bool) & (c > m[200]) & (macd > 0) & (macd > sg)).astype(float)).astype(bool)
        _, up = daily_flags(t, btc1.reindex(t).ffill().to_numpy())
        f4 = turn60(c)
        day = r1.assign(dd=r1.ts_utc // 86400).groupby("dd").close.last()
        fd = pd.Series(turn60(day.to_numpy()), index=day.index).shift(1)
        fday = pd.Series(t // 86400).map(fd).fillna(False).to_numpy(bool)
        lad = [m[10], m[30], m[60]]
        for i, pct in dsim(o, h, l, c, atr_of(h, l, c), lad, sig & up, *LADX, 0.001, 300) + dsim(o, h, l, c, atr_of(h, l, c), lad, sig & ~up, *FOURX, 0.001, 300):
            y = pd.to_datetime(t[i], unit="s").year
            rows.append(dict(코인=s, pct=pct, f4=bool(f4[i]), fd=bool(fday[i]), 기간="2018~22" if y < 2023 else "2023~"))
    D = pd.DataFrame(rows)
    split("코인 📊 4시간봉 정배열 (BTC·XRP) — 4시간봉 60선 상승 전환", D, "f4")
    split("코인 📊 4시간봉 정배열 (BTC·XRP) — 일봉 60선 상승 전환", D, "fd")
    for s, g in D.groupby("코인"):
        print(f"   {s}: 일봉 ⭐ {g[g.fd].pct.mean():+.2f}% ({int(g.fd.sum())}번) vs {g[~g.fd].pct.mean():+.2f}% · 4h ⭐ {g[g.f4].pct.mean():+.2f}% ({int(g.f4.sum())}번) vs {g[~g.f4].pct.mean():+.2f}%")


def futures():
    rows = []
    for sym in ("NQ=F", "GC=F", "CL=F"):
        y = yf.download(sym, start="1999-01-01", interval="1d", progress=False, auto_adjust=False)
        y.columns = [q[0] if isinstance(q, tuple) else q for q in y.columns]
        y = y.dropna(subset=["Open", "High", "Low", "Close"])
        y = y[(y.Close > 0) & (y.Low > 0)]
        o, h, l, c = (y[k].to_numpy(float) for k in ("Open", "High", "Low", "Close"))
        atr = atr_of(h, l, c)
        dv, dt, _, _ = E.major_down_line(h, c, atr, 5, 250)
        K = 2 * float(np.nanmax(h))
        uv, _, _, _ = E.major_down_line(K - l, K - c, atr, 5, 250)
        uv = K - uv
        cs = pd.Series(c)
        reg = np.nan_to_num((cs.rolling(50).mean() > cs.rolling(200).mean()).to_numpy().astype(float)).astype(bool)
        pc = sh(c)
        with np.errstate(invalid="ignore"):
            buy = np.nan_to_num(((c > dv) & (pc <= sh(dv)) & (dt >= 2)).astype(float)).astype(bool) & reg
            upx = np.nan_to_num(((c < uv) & (pc >= sh(uv))).astype(float)).astype(bool)
        from research_tl_coin_stock import sim_long
        f60 = turn60(c)
        t = y.index.tz_localize("UTC").as_unit("s").astype("int64").to_numpy()
        tick = {"NQ=F": 0.25, "GC=F": 0.1, "CL=F": 0.01}[sym]
        for ts_, r, ret in sim_long(o, l, c, atr, t, buy, 1.5, 1.5 * tick / float(np.median(c)), exit_arr=upx):
            i = int(np.searchsorted(t, ts_)) - 1
            yy = pd.to_datetime(ts_, unit="s").year
            rows.append(dict(종목=sym[:2], pct=ret, R=r, flag=bool(f60[i]), 기간="~2009" if yy < 2010 else ("2010~19" if yy < 2020 else "2020~")))
    D = pd.DataFrame(rows)
    split("선물 📐 일봉 추세선 (엔진과 같은 매도, 3종목 2000~) — 일봉 60선 상승 전환", D)
    for s, g in D.groupby("종목"):
        print(f"   {s}: ⭐ {g[g.flag].pct.mean():+.2f}% ({int(g.flag.sum())}번) vs {g[~g.flag].pct.mean():+.2f}%")


if __name__ == "__main__":
    {"주식": stocks, "코인": coins, "선물": futures}[sys.argv[1]]()
