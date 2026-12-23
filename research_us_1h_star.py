"""미국 — 지금 📈📐 1시간봉 노란 선 알림 규칙 + 코스피에서 찾은 새 ⭐를 '그 당시' 거래대금 상위 150으로 검증 (S&P500 + 사이트 미국 종목 523, 최근 2년)
유니버스: 매달 첫 거래일 최근 60거래일 달러 거래대금 중앙값 순위 상위 150 · 규칙·⭐·매도는 코스피 시험과 같음 · ⭐⭐ 시장 = S&P500 20일 +3% · 비용 한쪽 0.1%
"""
from __future__ import annotations

import sys
import time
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

OUT = ROOT / "research_out" / "us_all"


def get(kind, syms, **kw):
    f = OUT / f"{kind}.csv.gz"
    H = pd.read_csv(f) if f.exists() else pd.DataFrame(columns=["code", "ts", "open", "high", "low", "close", "volume"])
    todo = [s for s in syms if s not in set(H.code)]
    parts = [H]
    for k in range(0, len(todo), 50):
        ch = todo[k:k + 50]
        try:
            X = yf.download(ch, group_by="ticker", auto_adjust=True, progress=False, threads=True, **kw)
        except Exception as exc:  # noqa: BLE001
            print("실패", exc); time.sleep(30); continue
        for c in ch:
            try:
                x = X[c].dropna(subset=["Close"])
            except Exception:  # noqa: BLE001
                continue
            if len(x) < 200:
                continue
            idx = x.index.tz_convert("UTC") if x.index.tz is not None else x.index.tz_localize("UTC")
            parts.append(pd.DataFrame({"code": c, "ts": idx.as_unit("s").astype("int64"), "open": x.Open.to_numpy(), "high": x.High.to_numpy(),
                                       "low": x.Low.to_numpy(), "close": x.Close.to_numpy(), "volume": x.Volume.to_numpy(float)}))
        pd.concat(parts).to_csv(f, index=False)
        print(f"  {kind} {k + len(ch)}/{len(todo)}", flush=True)
        time.sleep(5)
    return pd.concat(parts)


def main():
    pd.set_option("display.width", 230)
    syms = pd.read_csv(OUT / "list.csv").symbol.tolist()
    D = get("daily", syms, period="3y", interval="1d")
    D["date"] = pd.to_datetime(D.ts, unit="s").dt.strftime("%Y-%m-%d")
    D["val"] = D.close * D.volume
    V = D.pivot_table(index="date", columns="code", values="val").sort_index()
    med = V.rolling(60, min_periods=40).median()
    mf = pd.Series(V.index).groupby(pd.Series(V.index).str[:7]).first().values
    Rk = med.loc[mf].rank(axis=1, ascending=False, method="first").reindex(V.index).ffill()
    since = (pd.Timestamp.today() - pd.Timedelta(days=725)).strftime("%Y-%m-%d")
    codes = sorted(c for c in Rk.columns if (Rk.loc[since:, c] <= 150).any())
    from futures_engine import stock_tl_engine as S
    alert = {s for s, _ in S.US}
    print(f"지난 2년 그 당시 상위 150 경험 {len(codes)}종목 · 지금 알림 29종목 중 포함 {len(alert & set(codes))}", flush=True)
    H = get("h1", codes, period="730d", interval="1h")
    H = H[H.code.isin(codes)]
    y = yf.download("^GSPC", start="2022-01-01", interval="1d", progress=False, auto_adjust=False)
    y.columns = [q[0] if isinstance(q, tuple) else q for q in y.columns]
    ix = pd.Series(y.Close.to_numpy(float), index=(y.index.tz_localize(None) if y.index.tz is not None else y.index).normalize())
    i20s = (ix.pct_change(20) * 100).shift(1)
    rows = []
    for c, h1 in H.groupby("code"):
        h1 = h1.sort_values("ts").reset_index(drop=True)
        if len(h1) < 1500:
            continue
        o, h, l, cl = (h1[k].to_numpy(float) for k in ("open", "high", "low", "close"))
        t = h1.ts.to_numpy(np.int64)
        pc = sh(cl)
        atr = pd.Series(np.fmax(np.fmax(h - l, np.abs(h - pc)), np.abs(l - pc))).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean().to_numpy()
        dv, dt, _, _ = E.major_down_line(h, cl, atr)
        cs = pd.Series(cl)
        m = {w: cs.rolling(w).mean().to_numpy() for w in (5, 10, 25, 30, 40, 60, 75)}
        r14 = rsi(cl, 14)
        dd = D[D.code == c]
        dc = pd.Series(dd.close.to_numpy(float), index=pd.to_datetime(dd.date)); dh = pd.Series(dd.high.to_numpy(float), index=dc.index)
        day = pd.DatetimeIndex(pd.to_datetime(t - 5 * 3600, unit="s")).normalize()
        reg = (dc.rolling(50).mean() > dc.rolling(200).mean()).shift(1).reindex(day, method="ffill").fillna(False).to_numpy(bool)
        hi = ((dc / dh.rolling(250, min_periods=120).max() - 1) * 100).shift(1).reindex(day, method="ffill").to_numpy()
        dm60 = dc.rolling(60).mean(); s60 = dm60 / dm60.shift(5) - 1
        d60t = ((s60 > 0) & (s60 < 0).rolling(21, min_periods=1).max().astype(bool)).shift(1).reindex(day, method="ffill").fillna(False).to_numpy(bool)
        i20 = i20s.reindex(day, method="ffill").to_numpy()
        rk = Rk[c].reindex(day.strftime("%Y-%m-%d")).ffill().to_numpy() if c in Rk.columns else np.full(len(t), np.nan)
        with np.errstate(invalid="ignore"):
            buy = np.nan_to_num(((cl > dv) & (pc <= sh(dv)) & (dt >= 3) & (m[5] > m[25]) & (m[25] > m[75])).astype(float)).astype(bool) & reg
            star = np.nan_to_num(((r14 > 65.9) & (hi > -18.3) & ((cl - m[60]) / atr > 2.78)).astype(float)).astype(bool)
        star2 = star & (np.nan_to_num(i20 >= 3.01).astype(bool) | d60t)
        for nm, mask in (("그 당시 상위 150", np.nan_to_num(rk <= 150).astype(bool)), ("지금 알림 29종목", np.full(len(t), c in alert))):
            for ei, pct in sim(o, h, l, cl, atr, [m[10], m[30], m[60]], buy & mask, *LADX, 0.001, 500):
                rows.append(dict(종목=c, 범위=nm, ts=int(t[ei]), pct=pct, 별=bool(star[ei - 1]), 별2=bool(star2[ei - 1])))
    T = pd.DataFrame(rows)
    T.to_csv(OUT / "star_trades.csv", index=False)
    mid = T.ts.median()
    ex = lambda s_: s_.sort_values().iloc[: max(1, int(len(s_) * 0.99))].mean() if len(s_) else np.nan  # noqa: E731
    out = []
    for nm, g in T.groupby("범위"):
        for lab, m_ in (("전체", np.ones(len(g), bool)), ("⭐", g.별.to_numpy()), ("⭐⭐", g.별2.to_numpy()), ("표시 없음", ~g.별.to_numpy())):
            x = g[m_]
            out.append(dict(범위=nm, 구분=lab, 거래=len(x), 종목=x.종목.nunique(), 승률=(x.pct > 0).mean() * 100, 평균=x.pct.mean(), 큰거래뺀=ex(x.pct),
                            앞1년=x[x.ts < mid].pct.mean(), 뒤1년=x[x.ts >= mid].pct.mean()))
    print(pd.DataFrame(out).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
