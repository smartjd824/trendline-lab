"""안랩형 '신호 임박' 미리 알림 — 임박 조건이 실제 신호로 얼마나 이어지는지 (코스닥 80 · 안랩, 일봉 2020~)
신호(최종 안랩형): 노란 선(120/250, 2번+) 돌파 & 20일 최고가 돌파 & 모임(전날 5·20·40 간격 ≤ 4%) & 거래량 3배 & 고가 마감 & 1년 고점 30% 안
임박(돌파 전): 모임 & 1년 고점 30% 안 & 종가 < 노란 선 · 20일 최고가 & 둘 다 3% 안 (+거래량 조건 0 / 1.5배 / 2배)
같은 종목 임박은 10일에 한 번만 셈 · 이어짐 = 임박 뒤 5일 안에 신호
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
from research_kosdaq_rule import sh, nz  # noqa: E402


def calc(d):
    o, h, l, c, v = (d[k].to_numpy(float) for k in ("open", "high", "low", "close", "volume"))
    pc = sh(c)
    atr = pd.Series(np.fmax(np.fmax(h - l, np.abs(h - pc)), np.abs(l - pc))).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean().to_numpy()
    cs = pd.Series(c)
    m = {w: cs.rolling(w).mean().to_numpy() for w in (5, 20, 40)}
    with np.errstate(invalid="ignore", divide="ignore"):
        d1, t1, _, _ = E.major_down_line(h, c, atr, 3, 120)
        d2, t2, _, _ = E.major_down_line(h, c, atr, 5, 250)
        y1 = np.where(t1 >= 2, d1, np.nan); y2 = np.where(t2 >= 2, d2, np.nan)
        yl = np.fmin(y1, y2)                                         # 가까운(낮은) 노란 선
        hh = pd.Series(h).rolling(20).max().shift(1).to_numpy()
        volr = v / pd.Series(v).rolling(20, min_periods=10).mean().shift(1).to_numpy()
        sp = (np.fmax(np.fmax(m[5], m[20]), m[40]) - np.fmin(np.fmin(m[5], m[20]), m[40])) / c
        gather = nz(sh(sp) <= 0.04)
        hi1y = nz(c >= 0.7 * pd.Series(h).rolling(250, min_periods=120).max().to_numpy())
        ybrk = nz((c > y1) & (pc <= sh(y1))) | nz((c > y2) & (pc <= sh(y2)))
        sig = ybrk & nz(c > hh) & gather & nz(volr >= 3) & nz((c - l) >= 0.75 * (h - l)) & hi1y
        near0 = gather & hi1y & nz(c < yl) & nz(c < hh) & nz(c >= 0.97 * yl) & nz(c >= 0.97 * hh)
        h20 = nz(c > hh)
        half = h20 & gather & hi1y & nz(c < yl)                     # 20일 최고가는 넘었고 노란 선만 남음
    return sig, {"임박(거래량 상관없음)": near0, "임박+거래량 2배": near0 & nz(volr >= 2),
                 "절반: 20일 최고가+거래량 2배, 노란 선 5% 안": half & nz(volr >= 2) & nz(c >= 0.95 * yl),
                 "절반: 20일 최고가+거래량 3배, 노란 선 5% 안": half & nz(volr >= 3) & nz(c >= 0.95 * yl),
                 "절반: 20일 최고가+거래량 3배, 노란 선 10% 안": half & nz(volr >= 3) & nz(c >= 0.90 * yl),
                 "절반: 20일 최고가+거래량 3배+고가 마감, 노란 선 10% 안": half & nz(volr >= 3) & nz(c >= 0.90 * yl) & nz((c - l) >= 0.75 * (h - l))}


def main():
    pd.set_option("display.width", 220)
    from config import ASSETS
    from strategy_lab import build_indicator_map
    import yfinance as yf
    ind = build_indicator_map()
    srcs = [(a["name"], ind[a["symbol"]]) for a in ASSETS if a["symbol"] in ind and a["market"] == "KOSDAQ"]
    y = yf.download("053800.KQ", start="2018-06-01", interval="1d", progress=False, auto_adjust=False)
    y.columns = [q[0] if isinstance(q, tuple) else q for q in y.columns]
    y = y.dropna()
    ahn = pd.DataFrame({"date": y.index.strftime("%Y-%m-%d"), "open": y.Open.to_numpy(float), "high": y.High.to_numpy(float), "low": y.Low.to_numpy(float),
                        "close": y.Close.to_numpy(float), "volume": y.Volume.to_numpy(float)})
    stats = {}
    for nm, d in srcs + [("안랩", ahn)]:
        d = d.dropna(subset=["open", "high", "low", "close"]).reset_index(drop=True)
        if len(d) < 500:
            continue
        dates = pd.to_datetime(d["date"]).to_numpy()
        sig, NEAR = calc(d)
        ok = dates >= np.datetime64("2020-01-01")
        for k, nr in NEAR.items():
            st = stats.setdefault(k, dict(임박=0, 이어짐=0, 신호=0, 미리잡은신호=0))
            last = -99
            for i in np.flatnonzero(nr & ok):
                if i - last < 10:
                    continue
                last = i
                st["임박"] += 1
                if sig[i + 1: i + 6].any():
                    st["이어짐"] += 1
            for i in np.flatnonzero(sig & ok):
                st["신호"] += 1
                if nr[max(0, i - 5): i].any():
                    st["미리잡은신호"] += 1
            if nm == "안랩":
                sel = (dates >= np.datetime64("2026-09-01")) & (dates <= np.datetime64("2026-09-20"))
                st["안랩 9월 임박일"] = ", ".join(pd.to_datetime(dates[sel & nr]).strftime("%m-%d")) or "없음"
                st["안랩 9월 신호일"] = ", ".join(pd.to_datetime(dates[sel & sig]).strftime("%m-%d")) or "없음"
    out = []
    for k, st in stats.items():
        out.append(dict(임박조건=k, 해마다_임박=round(st["임박"] / 6.9), 신호로_이어짐=f"{st['이어짐'] / max(st['임박'], 1) * 100:.0f}%",
                        신호중_미리알림=f"{st['미리잡은신호'] / max(st['신호'], 1) * 100:.0f}% ({st['미리잡은신호']}/{st['신호']})",
                        안랩_임박=st.get("안랩 9월 임박일"), 안랩_신호=st.get("안랩 9월 신호일")))
    print(pd.DataFrame(out).to_string(index=False))


if __name__ == "__main__":
    main()
