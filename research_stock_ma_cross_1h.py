"""주식 대표 10개 · 1시간봉(야후 2년) — 5>60>40 → 5>40>60 신호가 어떤 지표·노란 선과 어울리는지
1단계: 신호 뒤 7·21·35봉(약 1·3·5거래일) 수익 · 지표별 (앞 1년 / 뒤 1년 나눠서)
2단계: 매매 규칙 (조건 조합 × 매도) — 그냥 보유와 비교 · 비용 미국 0.1% · 한국 0.25%
장세: 지수(S&P500 · 코스피) 일봉 50일선 위 (전날 기준)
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
from research_stock_ma_cross import STOCKS, INDEX, LADX, FOURX, frame, sim, sh  # noqa: E402

M40X = (3.0, None, 0, False)


def load_idx():
    idx = {}
    for mk, sym in INDEX.items():
        y = yf.download(sym, start="2022-01-01", interval="1d", progress=False, auto_adjust=True)
        y.columns = [q[0] if isinstance(q, tuple) else q for q in y.columns]
        y = y.dropna(subset=["Close"])
        ix = y.index.tz_localize(None) if y.index.tz is not None else y.index
        idx[mk] = pd.Series(y.Close.to_numpy(float), index=ix.normalize())
    return idx


def build(sym, idx):
    mk = "KR" if sym.endswith(".KS") else "US"
    y = yf.download(sym, period="730d", interval="1h", progress=False, auto_adjust=True)
    y.columns = [q[0] if isinstance(q, tuple) else q for q in y.columns]
    y = y.dropna(subset=["Open", "High", "Low", "Close"])
    o, h, l, c = (y[k].to_numpy(float) for k in ("Open", "High", "Low", "Close"))
    v = y.Volume.to_numpy(float)
    t = y.index.tz_convert("UTC").as_unit("s").astype("int64").to_numpy()
    pc = sh(c)
    atr = pd.Series(np.fmax(np.fmax(h - l, np.abs(h - pc)), np.abs(l - pc))).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean().to_numpy()
    cs = pd.Series(c)
    m = {w: cs.rolling(w).mean().to_numpy() for w in (5, 10, 30, 40, 60, 200)}
    r14 = rsi(c, 14)
    macd = (cs.ewm(span=12, adjust=False).mean() - cs.ewm(span=26, adjust=False).mean()).to_numpy()
    sg = pd.Series(macd).ewm(span=9, adjust=False).mean().to_numpy()
    dv, dt, _, _ = E.major_down_line(h, c, atr)
    nz = lambda x: np.nan_to_num(np.asarray(x, float)).astype(bool)  # noqa: E731
    with np.errstate(invalid="ignore", divide="ignore"):
        ready = (m[5] > m[60]) & (m[60] > m[40])
        ev = nz((m[5] > m[40]) & (m[40] > m[60]) & sh(ready.astype(float)).astype(bool))
        b2 = nz((c > dv) & (pc <= sh(dv)) & (dt >= 2))
        b3 = nz((c > dv) & (pc <= sh(dv)) & (dt >= 3))
        volr = v / pd.Series(v).rolling(20, min_periods=10).mean().shift(1).to_numpy()
    run, cnt = np.zeros(len(c)), 0
    for i in range(len(c)):
        cnt = cnt + 1 if ready[i] else 0
        run[i] = cnt
    reg = (idx[mk] > idx[mk].rolling(50).mean()).shift(1)
    tz_h = 9 if mk == "KR" else -5
    up = reg.reindex(pd.DatetimeIndex(pd.to_datetime(t + tz_h * 3600, unit="s")).normalize(), method="ffill").fillna(False).to_numpy(bool)
    atrq = pd.Series(atr / c).rolling(500, min_periods=200).rank(pct=True).to_numpy()
    F = dict(mk=mk, o=o, h=h, l=l, c=c, t=t, atr=atr, m=m, ev=ev, up=up, cost=0.0025 if mk == "KR" else 0.001,
             RSI14=r14, MACD0=nz(macd > 0), MACD시그널위=nz(macd > sg), 위200=nz(c > m[200]), 지수50위=up,
             거래량15=nz(volr >= 1.5), 변동성=atrq, 거리60=(c - m[60]) / atr, 준비기간=sh(run),
             노란선2돌파_24봉=pd.Series(b2.astype(float)).rolling(24, min_periods=1).max().to_numpy() > 0,
             노란선3돌파_24봉=pd.Series(b3.astype(float)).rolling(24, min_periods=1).max().to_numpy() > 0,
             노란선위=nz(c > dv) | ~np.isfinite(dv))
    return F


def main():
    pd.set_option("display.width", 260); pd.set_option("display.max_rows", 300)
    idx = load_idx()
    data = {nm: build(sym, idx) for sym, nm in STOCKS.items()}
    # 1단계
    rows = []
    for nm, F in data.items():
        c, o, t = F["c"], F["o"], F["t"]
        mid = t[300 + (len(t) - 300) // 2]
        for i in np.flatnonzero(F["ev"]):
            if i < 300 or i + 36 >= len(c):
                continue
            r = dict(종목=nm, 뒤=t[i] >= mid)
            for k in ("RSI14", "MACD0", "MACD시그널위", "위200", "지수50위", "거래량15", "변동성", "거리60", "준비기간", "노란선2돌파_24봉", "노란선3돌파_24봉", "노란선위"):
                r[k] = F[k][i]
            for k in (7, 21, 35):
                r[f"수익{k}"] = (c[i + k] / o[i + 1] - 1) * 100
            rows.append(r)
    S = pd.DataFrame(rows)
    base = np.mean([np.nanmean(np.r_[F["c"][21:], [np.nan] * 21][300:] / F["c"][300:] - 1) * 100 for F in data.values()])
    print(f"▶ 1단계: 신호 {len(S)}번 · 신호 뒤 평균 7봉 {S.수익7.mean():+.2f}% · 21봉 {S.수익21.mean():+.2f}% · 35봉 {S.수익35.mean():+.2f}% "
          f"· 21봉 오른 비율 {(S.수익21 > 0).mean() * 100:.0f}% (아무 때나 21봉 평균 {base:+.2f}%)")
    S["RSI구간"] = pd.cut(S.RSI14, [0, 50, 60, 70, 100], labels=["<50", "50~60", "60~70", "70+"])
    S["변동성구간"] = pd.cut(S.변동성, [0, .33, .66, 1.01], labels=["낮음", "중간", "높음"])
    S["60선거리"] = pd.cut(S.거리60, [-99, 1, 2, 99], labels=["<1ATR", "1~2ATR", "2ATR+"])
    S["준비기간구간"] = pd.cut(S.준비기간, [-1, 7, 21, 1e9], labels=["~7봉", "8~21봉", "22봉+"])
    out = []
    for col in ("RSI구간", "MACD0", "MACD시그널위", "위200", "지수50위", "거래량15", "변동성구간", "60선거리", "준비기간구간", "노란선2돌파_24봉", "노란선3돌파_24봉", "노란선위"):
        for val, g in S.groupby(col):
            out.append(dict(지표=col, 값=str(val), 신호=len(g), 평균21=g.수익21.mean(), 오른비율=(g.수익21 > 0).mean() * 100,
                            앞21=g[~g.뒤].수익21.mean(), 뒤21=g[g.뒤].수익21.mean(), 평균35=g.수익35.mean(),
                            플러스종목=sum(g[g.종목 == s].수익21.mean() > 0 for s in g.종목.unique())))
    print("\n▶ 지표별 신호 뒤 21봉(약 3거래일) 수익 % (앞 1년 / 뒤 1년)")
    print(pd.DataFrame(out).round(2).to_string(index=False))
    # 2단계: 매매
    rows, holds = [], {}
    for nm, F in data.items():
        o, h, l, c, atr, t, m, ev, up = (F[k] for k in ("o", "h", "l", "c", "atr", "t", "m", "ev", "up"))
        f2 = F["위200"] & F["MACD0"] & F["MACD시그널위"]
        ENT = {"신호만": ev, "신호+200+MACD": ev & f2, "신호+노란 선 돌파(24봉)": ev & F["노란선2돌파_24봉"], "신호+노란 선 위": ev & F["노란선위"],
               "신호+200+MACD+노란 선 위": ev & f2 & F["노란선위"], "신호+지수 50위": ev & up, "신호+거래량": ev & F["거래량15"],
               "신호+200+지수50위": ev & F["위200"] & up, "(비교) 노란 선 3번+ 돌파+200+MACD": nz3 if False else (np.r_[False, np.diff(F["노란선3돌파_24봉"].astype(int)) > 0] & f2)}
        lad = [m[10], m[30], m[60]]
        for en, es in ENT.items():
            for xn, parts in {"장세 바꾸기": [(es & up, LADX), (es & ~up, FOURX)], "사다리": [(es, LADX)], "1/3+본전": [(es, FOURX)],
                              "40선 이탈": [(es, M40X)]}.items():
                ld = [m[40]] * 3 if xn == "40선 이탈" else lad
                for s_, X in parts:
                    for ei, pct in sim(o, h, l, c, atr, ld, s_, *X, F["cost"], 300):
                        rows.append(dict(종목=nm, 매수=en, 매도=xn, ts=int(t[ei]), pct=pct))
        holds[nm] = (c[-1] / c[300] - 1) * 100
    D = pd.DataFrame(rows)
    D.to_csv(ROOT / "research_out" / "stock_ma_cross_1h.csv", index=False)
    mid_t = np.median(D.ts)
    out = []
    for (en, xn), g in D.groupby(["매수", "매도"], sort=False):
        per = [comp(g[g.종목 == s].sort_values("ts").pct) for s in data]
        pf = [comp(g[(g.종목 == s) & (g.ts < mid_t)].sort_values("ts").pct) for s in data]
        pb = [comp(g[(g.종목 == s) & (g.ts >= mid_t)].sort_values("ts").pct) for s in data]
        out.append(dict(매수=en, 매도=xn, 거래=len(g), 승률=(g.pct > 0).mean() * 100, 평균1회=g.pct.mean(), 종목평균=np.mean(per),
                        앞=np.mean(pf), 뒤=np.mean(pb), 플러스종목=sum(x > 0 for x in per), 보유보다나은종목=sum(x > holds[s] for x, s in zip(per, data)),
                        낙폭=np.mean([mdd(g[g.종목 == s].sort_values("ts").pct) for s in data])))
    R = pd.DataFrame(out).sort_values("종목평균", ascending=False)
    print(f"\n▶ 2단계 매매 — 그냥 보유 종목 평균 {np.mean(list(holds.values())):+.0f}% (" + " · ".join(f"{k} {v:+.0f}" for k, v in holds.items()) + ")")
    print(R.head(20).round(1).to_string(index=False))


if __name__ == "__main__":
    main()
