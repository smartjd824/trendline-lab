"""RSI 다이버전스 시험 — 지금 알림 전략에 붙여 보기 + 단독 롱/숏

다이버전스 (RSI14 · 좌우 K봉 바닥/꼭지 · 직전 바닥/꼭지와 5~60봉 간격 · 오른쪽 K봉 지나야 확인 → 그 봉부터 사용)
  상승  : 가격 저점 더 낮음 & RSI 저점 더 높음        히든 상승 : 가격 저점 더 높음 & RSI 저점 더 낮음
  하락  : 가격 고점 더 높음 & RSI 고점 더 낮음        히든 하락 : 가격 고점 더 낮음 & RSI 고점 더 높음
1) 매수 확인: 각 전략 매수 신호 직전 N봉 안에 상승(또는 히든 상승) 다이버전스가 있었나 → 있던 신호 vs 없던 신호
2) 매도: 보유 중 하락 다이버전스 확인되면 다음 봉 시가에 정리 → 전체 수익 비교
3) 단독: 상승 다이버전스 + 양봉 → 롱 / 하락 다이버전스 + 음봉 → 숏 (20선 반대로 마감이면 정리 · 손절 2ATR · 최대 40봉)
실행: python3 research_rsi_div.py 선물 | 코인 | 주식 | 단독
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
from research_rsi_5m import rsi  # noqa: E402
from research_coin_combo_1h import comp, mdd  # noqa: E402

OUT = ROOT / "research_out" / "rsi_div"
LADX, FOURX = (4.0, None, 0, False), (3.0, 2.0, 1 / 3, True)


def sh(a, k=1):
    return np.r_[np.full(k, np.nan), a[:-k]]


def atr_of(h, l, c):
    pc = sh(c)
    return pd.Series(np.fmax(np.fmax(h - l, np.abs(h - pc)), np.abs(l - pc))).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean().to_numpy()


def divergences(h, l, c, K=3, lo=5, hi=60):
    """확인된 봉(바닥/꼭지 + K) 위치에 표시: 상승 · 히든상승 · 하락 · 히든하락."""
    r = rsi(c, 14)
    n = len(c)
    out = {k: np.zeros(n, bool) for k in ("상승", "히든상승", "하락", "히든하락")}
    lmin = pd.Series(l).rolling(2 * K + 1, center=True).min().to_numpy()
    hmax = pd.Series(h).rolling(2 * K + 1, center=True).max().to_numpy()
    plo = np.flatnonzero(l == lmin)
    phi = np.flatnonzero(h == hmax)
    for piv, arr, kind in ((plo, l, "lo"), (phi, h, "hi")):
        prev = None
        for j in piv:
            t = j + K
            if t >= n or not np.isfinite(r[j]):
                continue
            if prev is not None and lo <= j - prev <= hi and np.isfinite(r[prev]):
                if kind == "lo":
                    if arr[j] < arr[prev] and r[j] > r[prev]:
                        out["상승"][t] = True
                    elif arr[j] > arr[prev] and r[j] < r[prev]:
                        out["히든상승"][t] = True
                else:
                    if arr[j] > arr[prev] and r[j] < r[prev]:
                        out["하락"][t] = True
                    elif arr[j] < arr[prev] and r[j] > r[prev]:
                        out["히든하락"][t] = True
            prev = j
    return out


def recent(flag, N):
    return pd.Series(flag.astype(float)).rolling(N + 1, min_periods=1).max().to_numpy() > 0


def sim(o, h, l, c, atr, lad, sig, stop_m, tp_m, frac, be, cost, warm, ex=None, cap=240):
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
                while st + 1 < len(lad) and lad[st][j] >= lad[st + 1][j]:
                    st += 1
                stage = max(stage, st)
                if (np.isfinite(lad[stage][j]) and c[j] < lad[stage][j]) or j - ei + 1 >= cap or (ex is not None and ex[j]):
                    parts.append((left, o[j + 1])); left = 0; j += 1; break
            j += 1
        if left > 0:
            parts.append((left, c[-1])); j = n - 1
        out.append((i, (sum(w * (px / ep - 1) for w, px in parts) - 2 * cost) * 100))
        i = j + 1
    return out


def run_strategy(name, unit, o, h, l, c, t, buy_sets, cost, warm, N, per_split):
    """buy_sets: [(sig, X, lad)] (장세에 따라 나뉜 매수). 1) 매수 확인 2) 매도 시험."""
    atr = atr_of(h, l, c)
    dv = divergences(h, l, c)
    bull, hbull, bear = recent(dv["상승"], N), recent(dv["히든상승"], N), dv["하락"]
    rows = []
    for exn, ex in (("기본", None), ("하락 다이버전스면 정리", bear)):
        for sig, X, lad in buy_sets:
            for i, pct in sim(o, h, l, c, atr, lad, sig, *X, cost, warm, ex=ex):
                rows.append(dict(전략=name, 단위=unit, 매도=exn, ts=int(t[i]), pct=pct, 상승다이버=bool(bull[i]), 히든상승=bool(hbull[i]),
                                 뒤=t[i] >= per_split))
    return rows


def report(D):
    pd.set_option("display.width", 250)
    for st, g0 in D.groupby("전략", sort=False):
        print(f"\n▶ {st}")
        g = g0[g0.매도 == "기본"]
        out = []
        for col in ("상승다이버", "히든상승"):
            for flag in (True, False):
                x = g[g[col] == flag]
                out.append({"구분": f"{col} {'있음' if flag else '없음'}", "거래": len(x), "승률": (x.pct > 0).mean() * 100 if len(x) else np.nan,
                            "1회평균": x.pct.mean(), "앞": x[~x.뒤].pct.mean(), "뒤": x[x.뒤].pct.mean()})
        print(pd.DataFrame(out).round(2).to_string(index=False))
        tot = []
        for exn, x in g0.groupby("매도", sort=False):
            per = [comp(x[x.단위 == u].sort_values("ts").pct) for u in x.단위.unique()]
            tot.append(dict(매도=exn, 거래=len(x), 승률=(x.pct > 0).mean() * 100, 평균1회=x.pct.mean(), 종목평균수익=np.mean(per),
                            앞=np.mean([comp(x[(x.단위 == u) & ~x.뒤].sort_values("ts").pct) for u in x.단위.unique()]),
                            뒤=np.mean([comp(x[(x.단위 == u) & x.뒤].sort_values("ts").pct) for u in x.단위.unique()])))
        print("  매도 비교:"); print(pd.DataFrame(tot).round(2).to_string(index=False))


# ------------------------------------------------------------------ 선물
def futures():
    STORE = ROOT / "futures_out" / "futures" / "store"
    rows = []
    for spec in E.FUTURES:
        safe = spec["symbol"].replace("=", "_")
        raw = pd.read_csv(STORE / "continuous" / f"{safe}_60m.csv")
        d, _ = E.apply_rolls(raw[["ts_utc", "open", "high", "low", "close", "volume"]], E.detect_rolls(spec, raw, STORE, []))
        d = d.sort_values("ts_utc").reset_index(drop=True)
        o, h, l, c = (d[k].to_numpy(float) for k in ("open", "high", "low", "close"))
        t = d.ts_utc.to_numpy(np.int64)
        y = yf.download(spec["symbol"], start="1999-01-01", interval="1d", progress=False, auto_adjust=False)
        y.columns = [q[0] if isinstance(q, tuple) else q for q in y.columns]
        y = y.dropna(subset=["Open", "High", "Low", "Close"])
        d1 = pd.DataFrame({"ts_utc": y.index.tz_localize("UTC").as_unit("s").astype("int64"), "close": y.Close.to_numpy(), "complete": True})
        reg = E.regime_on_hours(d1, t)
        cost = 1.5 * spec["tick"] / np.nanmedian(c)
        atr = atr_of(h, l, c)
        dvl, dt, _, _ = E.major_down_line(h, c, atr)
        cs = pd.Series(c)
        m = {w: cs.rolling(w).mean().to_numpy() for w in (5, 10, 25, 30, 60, 75)}
        with np.errstate(invalid="ignore"):
            buy = np.nan_to_num(((c > dvl) & (sh(c) <= sh(dvl)) & (dt >= 3) & reg & (m[5] > m[25]) & (m[25] > m[75])).astype(float)).astype(bool)
        rows += run_strategy("선물 📐 1시간봉 추세선 (3종목, 2024-07~)", spec["code"], o, h, l, c, t, [(buy, LADX, [m[10], m[30], m[60]])], cost, 500, 24, t[len(t) // 2])
        # 일봉 추세선 (2000~): 노란 선 2번+ 돌파 + 큰 흐름 · 매도는 일봉 연노랑 상승선 이탈 대신 사다리 10-30-60 손절 1.5ATR로 단순화
        od, hd, ld, cd = (y[k].to_numpy(float) for k in ("Open", "High", "Low", "Close"))
        td = d1.ts_utc.to_numpy(np.int64)
        ad = atr_of(hd, ld, cd)
        dvd, dtd, _, _ = E.major_down_line(hd, cd, ad, 5, 250)
        csd = pd.Series(cd)
        md = {w: csd.rolling(w).mean().to_numpy() for w in (10, 30, 50, 60, 200)}
        with np.errstate(invalid="ignore"):
            bd = np.nan_to_num(((cd > dvd) & (sh(cd) <= sh(dvd)) & (dtd >= 2) & (md[50] > md[200])).astype(float)).astype(bool)
        rows += run_strategy("선물 📐 일봉 추세선 (3종목, 2000~)", spec["code"], od, hd, ld, cd, td, [(bd, (1.5, None, 0, False), [md[10], md[30], md[60]])],
                             cost, 260, 10, pd.Timestamp("2013-01-01").timestamp())
        print(spec["code"], "끝", flush=True)
    D = pd.DataFrame(rows); OUT.mkdir(parents=True, exist_ok=True); D.to_csv(OUT / "futures.csv", index=False)
    report(D)


# ------------------------------------------------------------------ 코인
def coins():
    from research_delta import fetch, to4h
    from research_coin_improve import daily_flags
    raw = {s: fetch(s + "USDT") for s in ("BTC", "XRP", "LINK")}
    btc1 = raw["BTC"].set_index("ts_utc").close
    rows = []
    split = pd.Timestamp("2023-01-01").timestamp()
    for s in ("BTC", "XRP"):
        d = to4h(raw[s])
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
        lad = [m[10], m[30], m[60]]
        rows += run_strategy("코인 📊 4시간봉 정배열 (BTC·XRP, 2018~)", s, o, h, l, c, t, [(sig & up, LADX, lad), (sig & ~up, FOURX, lad)], 0.001, 300, 12, split)
    d = raw["LINK"]
    o, h, l, c = (d[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    t = d.ts_utc.to_numpy(np.int64)
    atr = atr_of(h, l, c)
    dvl, dt, _, _ = E.major_down_line(h, c, atr)
    cs = pd.Series(c)
    m = {w: cs.rolling(w).mean().to_numpy() for w in (10, 30, 60, 200)}
    macd = (cs.ewm(span=12, adjust=False).mean() - cs.ewm(span=26, adjust=False).mean()).to_numpy()
    sg = pd.Series(macd).ewm(span=9, adjust=False).mean().to_numpy()
    with np.errstate(invalid="ignore"):
        sig = np.nan_to_num(((c > dvl) & (sh(c) <= sh(dvl)) & (dt >= 3) & (c > m[200]) & (macd > 0) & (macd > sg)).astype(float)).astype(bool)
    _, up = daily_flags(t, btc1.reindex(t).ffill().to_numpy())
    lad = [m[10], m[30], m[60]]
    rows += run_strategy("코인 🪙 1시간봉 노란 선 (LINK, 2018~)", "LINK", o, h, l, c, t, [(sig & up, LADX, lad), (sig & ~up, FOURX, lad)], 0.001, 1500, 24, split)
    D = pd.DataFrame(rows); OUT.mkdir(parents=True, exist_ok=True); D.to_csv(OUT / "coins.csv", index=False)
    report(D)


# ------------------------------------------------------------------ 주식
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
        atr = atr_of(h, l, c)
        dvl, dt, _, _ = E.major_down_line(h, c, atr)
        cs = pd.Series(c)
        m = {w: cs.rolling(w).mean().to_numpy() for w in (5, 10, 25, 30, 60, 75)}
        dc = pd.Series(d1.Close.to_numpy(float), index=(d1.index.tz_localize(None) if d1.index.tz is not None else d1.index).normalize())
        regd = (dc.rolling(50).mean() > dc.rolling(200).mean()).shift(1)
        reg = regd.reindex(pd.DatetimeIndex(pd.to_datetime(t + (9 * 3600 if mk == "KR" else -5 * 3600), unit="s")).normalize(), method="ffill").fillna(False).to_numpy(bool)
        with np.errstate(invalid="ignore"):
            buy = np.nan_to_num(((c > dvl) & (sh(c) <= sh(dvl)) & (dt >= 3) & (m[5] > m[25]) & (m[25] > m[75])).astype(float)).astype(bool) & reg
        rows += run_strategy("주식 📈📐 1시간봉 노란 선 (59종목, 2년)", s, o, h, l, c, t, [(buy, LADX, [m[10], m[30], m[60]])], S.COST[mk], 500, 24, t[len(t) // 2])
    D = pd.DataFrame(rows); OUT.mkdir(parents=True, exist_ok=True); D.to_csv(OUT / "stocks.csv", index=False)
    report(D)


# ------------------------------------------------------------------ 단독 롱/숏
def standalone():
    pd.set_option("display.width", 250)
    sets = []
    for sym, nm, tick in (("NQ=F", "나스닥", 0.25), ("GC=F", "금", 0.1), ("CL=F", "원유", 0.01)):
        y = yf.download(sym, start="1999-01-01", interval="1d", progress=False, auto_adjust=False)
        y.columns = [q[0] if isinstance(q, tuple) else q for q in y.columns]
        y = y.dropna(subset=["Open", "High", "Low", "Close"])
        sets.append((f"{nm} 일봉", y.Open.to_numpy(float), y.High.to_numpy(float), y.Low.to_numpy(float), y.Close.to_numpy(float),
                     y.index.tz_localize("UTC").as_unit("s").astype("int64").to_numpy(), 1.5 * tick / float(y.Close.median()), pd.Timestamp("2013-01-01").timestamp()))
    from research_delta import fetch, to4h
    b = to4h(fetch("BTCUSDT"))
    sets.append(("비트코인 4시간봉", *(b[k].to_numpy(float) for k in ("open", "high", "low", "close")), b.ts_utc.to_numpy(np.int64), 0.001,
                 pd.Timestamp("2023-01-01").timestamp()))
    out = []
    for nm, o, h, l, c, t, cost, split in sets:
        atr = atr_of(h, l, c)
        dv = divergences(h, l, c)
        cs = pd.Series(c)
        m20, m50, m200 = (cs.rolling(w).mean().to_numpy() for w in (20, 50, 200))
        bull_reg = np.nan_to_num((m50 > m200).astype(float)).astype(bool)
        n = len(c)
        for side, kind, extra, label in ((1, "상승", np.ones(n, bool), "롱: 상승 다이버전스"), (1, "히든상승", bull_reg, "롱: 히든 상승 (큰 흐름 상승)"),
                                         (1, "상승", bull_reg, "롱: 상승 다이버전스 (큰 흐름 상승)"),
                                         (-1, "하락", np.ones(n, bool), "숏: 하락 다이버전스"), (-1, "하락", ~bull_reg, "숏: 하락 다이버전스 (큰 흐름 하락)"),
                                         (-1, "히든하락", ~bull_reg, "숏: 히든 하락 (큰 흐름 하락)")):
            with np.errstate(invalid="ignore"):
                sig = dv[kind] & extra & ((c > sh(c)) if side > 0 else (c < sh(c)))
            res, i = [], 260
            while i < n - 1:
                if not sig[i] or not np.isfinite(atr[i]):
                    i += 1; continue
                ei, ep = i + 1, o[i + 1]
                stop = ep - side * 2 * atr[i]
                j, xp = ei, None
                while j < n:
                    if (side > 0 and l[j] <= stop) or (side < 0 and h[j] >= stop):
                        xp = stop; break
                    if j + 1 < n and ((side > 0 and c[j] < m20[j]) or (side < 0 and c[j] > m20[j]) or j - ei + 1 >= 40):
                        xp = o[j + 1]; j += 1; break
                    j += 1
                if xp is None:
                    xp, j = c[-1], n - 1
                res.append((t[i], (side * (xp / ep - 1) - 2 * cost) * 100))
                i = j + 1
            r = pd.DataFrame(res, columns=["ts", "pct"])
            if not len(r):
                continue
            out.append(dict(대상=nm, 신호=label, 거래=len(r), 승률=(r.pct > 0).mean() * 100, 평균1회=r.pct.mean(),
                            앞=comp(r[r.ts < split].pct), 뒤=comp(r[r.ts >= split].pct), 전체=comp(r.pct), 낙폭=mdd(r.pct)))
    print(pd.DataFrame(out).round(2).to_string(index=False))


if __name__ == "__main__":
    {"선물": futures, "코인": coins, "주식": stocks, "단독": standalone}[sys.argv[1]]()
