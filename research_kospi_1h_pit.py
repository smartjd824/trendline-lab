"""지금 📈📐 주식 노란 선 알림 규칙(1시간봉)을 코스피 '그 당시' 거래대금 상위 150으로 검증 (야후 1시간봉 최근 2년)
규칙: 노란 선(좌우12·최근480봉, 3번+) 돌파 & 일봉 큰 흐름(50>200, 전날) & 1시간봉 5>25>75 → 사다리 10-30-60 · 손절 4ATR · 비용 0.25%
⭐ 초기 돌파(아직 5>40>60 전) 따로 · 비교: 지금 알림 코스피 29종목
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

OUT = ROOT / "research_out" / "kospi_all"


def main():
    pd.set_option("display.width", 230)
    D = pd.read_csv(OUT / "daily_2018.csv.gz")
    D["val"] = D.close * D.volume
    V = D.pivot_table(index="date", columns="code", values="val").sort_index()
    med = V.rolling(60, min_periods=40).median()
    mf = pd.Series(V.index).groupby(pd.Series(V.index).str[:7]).first().values
    Rk = med.loc[mf].rank(axis=1, ascending=False, method="first").reindex(V.index).ffill()
    since = (pd.Timestamp.today() - pd.Timedelta(days=725)).strftime("%Y-%m-%d")
    codes = sorted(c for c in Rk.columns if (Rk.loc[since:, c] <= 150).any())
    from futures_engine import stock_tl_engine as S
    alert = {s for s, _ in S.KR if s != "069500.KS"}
    print(f"지난 2년 그 당시 상위 150에 든 코스피 {len(codes)}종목 · 지금 알림 29종목 중 포함 {len(alert & set(codes))}", flush=True)
    f = OUT / "h1.csv.gz"
    H = pd.read_csv(f) if f.exists() else pd.DataFrame(columns=["code", "ts", "open", "high", "low", "close"])
    todo = [c for c in codes if c not in set(H.code)]
    parts = [H]
    for k in range(0, len(todo), 40):
        ch = todo[k:k + 40]
        try:
            X = yf.download(ch, period="730d", interval="1h", group_by="ticker", auto_adjust=True, progress=False, threads=True)
        except Exception as exc:  # noqa: BLE001
            print("실패", exc); time.sleep(30); continue
        for c in ch:
            try:
                x = X[c].dropna(subset=["Close"])
            except Exception:  # noqa: BLE001
                continue
            if len(x) < 1500:
                continue
            parts.append(pd.DataFrame({"code": c, "ts": x.index.tz_convert("UTC").as_unit("s").astype("int64"), "open": x.Open.to_numpy(), "high": x.High.to_numpy(),
                                       "low": x.Low.to_numpy(), "close": x.Close.to_numpy()}))
        pd.concat(parts).to_csv(f, index=False)
        print(f"  1시간봉 {k + len(ch)}/{len(todo)}", flush=True)
        time.sleep(6)
    H = pd.concat(parts)
    dl = D.copy(); dl["d"] = pd.to_datetime(dl.date)
    rows = []
    for c, h1 in H.groupby("code"):
        h1 = h1.sort_values("ts").reset_index(drop=True)
        o, h, l, cl = (h1[k].to_numpy(float) for k in ("open", "high", "low", "close"))
        t = h1.ts.to_numpy(np.int64)
        pc = sh(cl)
        atr = pd.Series(np.fmax(np.fmax(h - l, np.abs(h - pc)), np.abs(l - pc))).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean().to_numpy()
        dv, dt, _, _ = E.major_down_line(h, cl, atr)
        cs = pd.Series(cl)
        m = {w: cs.rolling(w).mean().to_numpy() for w in (5, 10, 25, 30, 40, 60, 75)}
        dd = dl[dl.code == c].set_index("d").close
        regd = (dd.rolling(50).mean() > dd.rolling(200).mean()).shift(1)
        day = pd.DatetimeIndex(pd.to_datetime(t + 9 * 3600, unit="s")).normalize()
        reg = regd.reindex(day, method="ffill").fillna(False).to_numpy(bool)
        rk = Rk[c].reindex(day.strftime("%Y-%m-%d")).ffill().to_numpy() if c in Rk.columns else np.full(len(t), np.nan)
        with np.errstate(invalid="ignore"):
            buy = np.nan_to_num(((cl > dv) & (pc <= sh(dv)) & (dt >= 3) & (m[5] > m[25]) & (m[25] > m[75])).astype(float)).astype(bool) & reg
            mid = np.nan_to_num(((m[5] > m[40]) & (m[40] > m[60])).astype(float)).astype(bool)
        for nm, mask in (("그 당시 상위 150", np.nan_to_num(rk <= 150)), ("지금 알림 29종목", np.full(len(t), c in alert))):
            for ei, pct in sim(o, h, l, cl, atr, [m[10], m[30], m[60]], buy & mask.astype(bool), *LADX, 0.0025, 500):
                rows.append(dict(종목=c, 범위=nm, ts=int(t[ei]), pct=pct, 별=not bool(mid[ei - 1])))
    T = pd.DataFrame(rows)
    mid_t = T.ts.median()
    out = []
    for (nm, st), g in list(T.groupby(["범위"])) and [((nm, None), g) for nm, g in T.groupby("범위")] + [((nm, True), g[g.별]) for nm, g in T.groupby("범위")]:
        out.append(dict(범위=nm, 구분="⭐만" if st else "전체", 거래=len(g), 종목=g.종목.nunique(), 승률=(g.pct > 0).mean() * 100, 평균=g.pct.mean(),
                        큰거래1퍼뺀=g.pct.sort_values().iloc[: max(1, int(len(g) * 0.99))].mean(), 앞1년=g[g.ts < mid_t].pct.mean(), 뒤1년=g[g.ts >= mid_t].pct.mean()))
    print(pd.DataFrame(out).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
