"""코스피 '그 당시' 상위 150 · 1시간봉 노란 선 알림 신호(2년) — ⭐ 조건 새로 찾기 (앞 1년으로 찾고 뒤 1년으로 확인)
특징(신호 봉): 초기 돌파(아직 5>40>60 전) · RSI14 · RSI 상승 다이버전스(24봉) · 60선 기울기 · 60선 상승 전환 · 200선 위 · 60선 거리(ATR) · ATR%
              · 노란 선 닿음 수 · 노란 선 길이(꼭지부터 봉 수) · 일봉 5>20>40 · 일봉 60선 상승 전환 · 일봉 RSI · 1년 고점 거리 · 일봉 20일 상승률 · 순위
              · 코스피 지수 50>200 · 지수 20일 상승률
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
from research_stock_ma_cross import sim, sh, LADX  # noqa: E402
from research_rsi_5m import rsi  # noqa: E402
from research_rsi_div import divergences  # noqa: E402

OUT = ROOT / "research_out" / "kospi_all"


def roll(x, n):
    return pd.Series(np.asarray(x, float)).rolling(n, min_periods=1).max().to_numpy() > 0


def main():
    pd.set_option("display.width", 260); pd.set_option("display.max_rows", 100)
    D = pd.read_csv(OUT / "daily_2018.csv.gz")
    D["val"] = D.close * D.volume
    V = D.pivot_table(index="date", columns="code", values="val").sort_index()
    med = V.rolling(60, min_periods=40).median()
    mf = pd.Series(V.index).groupby(pd.Series(V.index).str[:7]).first().values
    Rk = med.loc[mf].rank(axis=1, ascending=False, method="first").reindex(V.index).ffill()
    H = pd.read_csv(OUT / "h1.csv.gz")
    y = yf.download("^KS11", start="2017-01-01", interval="1d", progress=False, auto_adjust=False)
    y.columns = [q[0] if isinstance(q, tuple) else q for q in y.columns]
    ix = pd.Series(y.Close.to_numpy(float), index=(y.index.tz_localize(None) if y.index.tz is not None else y.index).normalize())
    ireg = (ix.rolling(50).mean() > ix.rolling(200).mean()).shift(1); i20 = (ix.pct_change(20) * 100).shift(1)
    rows = []
    for c, h1 in H.groupby("code"):
        h1 = h1.sort_values("ts").reset_index(drop=True)
        o, h, l, cl = (h1[k].to_numpy(float) for k in ("open", "high", "low", "close"))
        t = h1.ts.to_numpy(np.int64)
        pc = sh(cl)
        atr = pd.Series(np.fmax(np.fmax(h - l, np.abs(h - pc)), np.abs(l - pc))).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean().to_numpy()
        dv, dt, da, _ = E.major_down_line(h, cl, atr)
        cs = pd.Series(cl)
        m = {w: cs.rolling(w).mean().to_numpy() for w in (5, 10, 25, 30, 40, 60, 75, 200)}
        r14 = rsi(cl, 14)
        div = roll(divergences(h, l, cl)["상승"], 24)
        s60 = (m[60] / sh(m[60], 5) - 1) * 100
        t60 = (s60 > 0) & roll(np.nan_to_num(s60 < 0), 20)
        dd = D[D.code == c].set_index(pd.to_datetime(D[D.code == c].date))
        dc = dd.close
        dm = {w: dc.rolling(w).mean() for w in (5, 20, 40, 50, 60, 200)}
        dfeat = pd.DataFrame({"reg": dm[50] > dm[200], "al": (dm[5] > dm[20]) & (dm[20] > dm[40]),
                              "d60t": ((dm[60] / dm[60].shift(5) - 1) > 0) & ((dm[60] / dm[60].shift(5) - 1) < 0).rolling(21, min_periods=1).max().astype(bool),
                              "drsi": pd.Series(rsi(dc.to_numpy(), 14), index=dc.index), "hi": (dc / dd.high.rolling(250, min_periods=120).max() - 1) * 100,
                              "r20": dc.pct_change(20) * 100}).shift(1)
        day = pd.DatetimeIndex(pd.to_datetime(t + 9 * 3600, unit="s")).normalize()
        F = dfeat.reindex(day, method="ffill")
        reg = F.reg.fillna(False).to_numpy(bool)
        rk = Rk[c].reindex(day.strftime("%Y-%m-%d")).ffill().to_numpy() if c in Rk.columns else np.full(len(t), np.nan)
        with np.errstate(invalid="ignore"):
            buy = np.nan_to_num(((cl > dv) & (pc <= sh(dv)) & (dt >= 3) & (m[5] > m[25]) & (m[25] > m[75])).astype(float)).astype(bool) & reg & np.nan_to_num(rk <= 150).astype(bool)
            mid = np.nan_to_num(((m[5] > m[40]) & (m[40] > m[60])).astype(float)).astype(bool)
        for ei, pct in sim(o, h, l, cl, atr, [m[10], m[30], m[60]], buy, *LADX, 0.0025, 500):
            i = ei - 1
            dk = day[i]
            rows.append(dict(종목=c, ts=int(t[ei]), pct=pct, 초기돌파=int(not mid[i]), RSI=r14[i], 다이버전스=int(div[i]), 기울기60=s60[i], 전환60=int(t60[i]),
                             위200=int(cl[i] > m[200][i]), 거리60=(cl[i] - m[60][i]) / atr[i], ATR퍼=atr[i] / cl[i] * 100, 닿음=int(dt[i]), 선길이=int(i - da[i]) if da[i] >= 0 else np.nan,
                             일봉정배열=int(bool(F.al.iloc[i])), 일봉60전환=int(bool(F.d60t.iloc[i])), 일봉RSI=F.drsi.iloc[i], 고점거리=F.hi.iloc[i], 일봉20일=F.r20.iloc[i],
                             순위=rk[i], 지수흐름=int(bool(ireg.reindex([dk], method="ffill").iloc[0])), 지수20일=i20.reindex([dk], method="ffill").iloc[0]))
    T = pd.DataFrame(rows)
    T.to_csv(OUT / "star_feats.csv", index=False)
    mid_t = T.ts.median()
    tr, te = T[T.ts < mid_t], T[T.ts >= mid_t]
    print(f"신호 {len(T)}번 · 찾기(앞 1년) {len(tr)}번 평균 {tr.pct.mean():+.2f}% · 확인(뒤 1년) {len(te)}번 평균 {te.pct.mean():+.2f}%")
    feats = [x for x in T.columns if x not in ("종목", "ts", "pct")]
    out = []
    for f in feats:
        x, xt = tr[[f, "pct"]].dropna(), te[[f, "pct"]].dropna()
        if x[f].nunique() <= 2:
            for v in sorted(x[f].unique()):
                out.append(dict(특징=f"{f}={v}", 찾기_비율=(x[f] == v).mean() * 100, 찾기_해당=x[x[f] == v].pct.mean(), 찾기_나머지=x[x[f] != v].pct.mean(),
                                확인_해당=xt[xt[f] == v].pct.mean(), 확인_나머지=xt[xt[f] != v].pct.mean(), 확인_승률=(xt[xt[f] == v].pct > 0).mean() * 100))
            continue
        for lab, q in (("상위 1/3", x[f].quantile(2 / 3)), ("하위 1/3", x[f].quantile(1 / 3))):
            sel = (x[f] >= q) if lab == "상위 1/3" else (x[f] <= q)
            selt = (xt[f] >= q) if lab == "상위 1/3" else (xt[f] <= q)
            out.append(dict(특징=f"{f} {lab} ({'≥' if lab == '상위 1/3' else '≤'}{q:.3g})", 찾기_비율=sel.mean() * 100, 찾기_해당=x[sel].pct.mean(), 찾기_나머지=x[~sel].pct.mean(),
                            확인_해당=xt[selt].pct.mean(), 확인_나머지=xt[~selt].pct.mean(), 확인_승률=(xt[selt].pct > 0).mean() * 100))
    O = pd.DataFrame(out)
    O["찾기_차이"] = O.찾기_해당 - O.찾기_나머지
    O["확인_차이"] = O.확인_해당 - O.확인_나머지
    O["같은방향"] = np.sign(O.찾기_차이) == np.sign(O.확인_차이)
    print(O.sort_values("찾기_차이", ascending=False).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
