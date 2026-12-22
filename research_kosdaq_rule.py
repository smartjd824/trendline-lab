"""코스닥 전용 규칙 찾기 (일봉 2020~, 사이트 코스닥 80종목) — 안랩 2026-09-11 같은 자리를 잡는지도 확인
매수: Y120 짧은 노란 선 돌파(좌우3·최근120, 2번+) · Y250 긴 노란 선 돌파(좌우5·최근250, 2번+) · MAX 5·20·40일선을 하루에 모두 돌파 · H20 20일 최고가 돌파
거름망: 큰 흐름(없음/50>200) × 거래량(없음/2배/3배) × 위치(없음/장기선 아래 5% 안 = 150·200일선 바로 아래) × 모임(없음/5·20·40 간격 ≤ 4%)
매도: 사다리 10-30-60·손절 4ATR / 20일선 아래 마감·손절 2ATR / +2ATR 1/3 이익 실현 + 본전·나머지 사다리·손절 3ATR (모두 최대 120봉)
기준: 세 기간(2020~21 · 2022~23 · 2024~) 모두 1회 평균 플러스 & 거래 60+ → 코스피에도 같은 규칙으로 확인
"""
from __future__ import annotations

import itertools
import os
import sys
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import futures_engine.engine as E  # noqa: E402

G = {}


def _init(g):
    global G
    G = g


def sh(a, k=1):
    return np.r_[np.full(k, np.nan), a[:-k]]


def nz(x):
    return np.nan_to_num(np.asarray(x, float)).astype(bool)


def sim(o, h, l, c, atr, sig, mode, lines, cost, warm=260):
    out, i, n = [], warm, len(c)
    while i < n - 1:
        if not sig[i] or not np.isfinite(atr[i]) or atr[i] <= 0:
            i += 1; continue
        ei, ep, a = i + 1, o[i + 1], atr[i]
        if mode == "사다리":
            stop, tp, lad = ep - 4 * a, None, lines["lad"]
        elif mode == "20선 이탈":
            stop, tp, lad = ep - 2 * a, None, [lines["m20"]]
        else:
            stop, tp, lad = ep - 3 * a, ep + 2 * a, lines["lad"]
        parts, left, stage, j = [], 1.0, 0, ei
        while j < n and left > 0:
            if l[j] <= stop:
                parts.append((left, min(o[j], stop) if j > ei else stop)); left = 0; break
            if tp is not None and h[j] >= tp:
                parts.append((1 / 3, max(o[j], tp) if j > ei else tp)); left -= 1 / 3; tp = None; stop = max(stop, ep)
            if j + 1 < n:
                st = 0
                while st + 1 < len(lad) and lad[st][j] >= lad[st + 1][j]:
                    st += 1
                stage = max(stage, st)
                if (np.isfinite(lad[stage][j]) and c[j] < lad[stage][j]) or j - ei + 1 >= 120:
                    parts.append((left, o[j + 1])); left = 0; j += 1; break
            j += 1
        if left > 0:
            parts.append((left, c[-1])); j = n - 1
        out.append((i, (sum(w * (px / ep - 1) for w, px in parts) - 2 * cost) * 100))
        i = j + 1
    return out


def build(o, h, l, c, v):
    pc = sh(c)
    atr = pd.Series(np.fmax(np.fmax(h - l, np.abs(h - pc)), np.abs(l - pc))).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean().to_numpy()
    cs = pd.Series(c)
    m = {w: cs.rolling(w).mean().to_numpy() for w in (5, 10, 20, 30, 40, 50, 60, 150, 200)}
    with np.errstate(invalid="ignore", divide="ignore"):
        d1, t1, _, _ = E.major_down_line(h, c, atr, 3, 120)
        d2, t2, _, _ = E.major_down_line(h, c, atr, 5, 250)
        top = np.fmax(np.fmax(m[5], m[20]), m[40])
        ENT = {"Y120 짧은 노란 선": nz((c > d1) & (pc <= sh(d1)) & (t1 >= 2)), "Y250 긴 노란 선": nz((c > d2) & (pc <= sh(d2)) & (t2 >= 2)),
               "MAX 단기선 한꺼번에": nz((c > top) & (pc <= sh(top)) & (c > o)), "H20 20일 최고가": nz((c > sh(pd.Series(h).rolling(20).max().to_numpy())))}
        volr = v / pd.Series(v).rolling(20, min_periods=10).mean().shift(1).to_numpy()
        lng_hi, lng_lo = np.fmax(m[150], m[200]), np.fmin(m[150], m[200])
        sp = (top - np.fmin(np.fmin(m[5], m[20]), m[40])) / c
        F = {"흐름": {"상관없음": np.ones(len(c), bool), "큰 흐름↑": nz(m[50] > m[200])},
             "거래량": {"상관없음": np.ones(len(c), bool), "2배": nz(volr >= 2), "3배": nz(volr >= 3)},
             "위치": {"상관없음": np.ones(len(c), bool), "장기선 바로 아래": nz((c < lng_hi) & (c >= 0.95 * lng_lo))},
             "모임": {"상관없음": np.ones(len(c), bool), "모임 ≤4%": nz(sh(sp) <= 0.04)}}
    return atr, {"lad": [m[10], m[30], m[60]], "m20": m[20]}, ENT, F


def one(args):
    sym, mkt, df = args
    from backend.rotation import COST
    d = (G["ind"][sym] if df is None else df).dropna(subset=["open", "high", "low", "close"]).reset_index(drop=True)
    if len(d) < 500:
        return []
    o, h, l, c, v = (d[k].to_numpy(float) for k in ("open", "high", "low", "close", "volume"))
    if (c <= 0).any():
        return []
    t = pd.to_datetime(d["date"]).to_numpy()
    atr, lines, ENT, F = build(o, h, l, c, v)
    rows = []
    for en, es in ENT.items():
        for (fn, fm), (vn, vm), (pn, pm), (sn, sm) in itertools.product(F["흐름"].items(), F["거래량"].items(), F["위치"].items(), F["모임"].items()):
            sig = es & fm & vm & pm & sm
            for xn in ("사다리", "20선 이탈", "1/3+본전"):
                for i, pct in sim(o, h, l, c, atr, sig, xn, lines, COST.get(mkt, 0.0025)):
                    if t[i] < np.datetime64("2020-01-01"):
                        continue
                    y = pd.Timestamp(t[i]).year
                    rows.append((mkt, sym, en, fn, vn, pn, sn, xn, str(pd.Timestamp(t[i]).date()), pct,
                                 "2020~21" if y <= 2021 else ("2022~23" if y <= 2023 else "2024~")))
    return rows


def main():
    pd.set_option("display.width", 280); pd.set_option("display.max_rows", 200)
    from config import ASSETS
    from strategy_lab import build_indicator_map
    import yfinance as yf
    ind = build_indicator_map()
    jobs = [(a["symbol"], a["market"], None) for a in ASSETS if a["symbol"] in ind and a["market"] in ("KOSDAQ", "KOSPI")]
    y = yf.download("053800.KQ", start="2018-06-01", interval="1d", progress=False, auto_adjust=False)
    y.columns = [q[0] if isinstance(q, tuple) else q for q in y.columns]
    y = y.dropna()
    ahn = pd.DataFrame({"date": y.index.strftime("%Y-%m-%d"), "open": y.Open.to_numpy(float), "high": y.High.to_numpy(float), "low": y.Low.to_numpy(float),
                        "close": y.Close.to_numpy(float), "volume": y.Volume.to_numpy(float)})
    jobs.append(("053800.KQ", "AHNLAB", ahn))
    with Pool(max(1, (os.cpu_count() or 2) - 1), initializer=_init, initargs=({"ind": ind},)) as pool:
        D = pd.DataFrame([r for part in pool.imap_unordered(one, jobs, chunksize=3) for r in part],
                         columns=["시장", "종목", "매수", "흐름", "거래량", "위치", "모임", "매도", "날짜", "pct", "기간"])
    D.to_csv(ROOT / "research_out" / "kosdaq_rule.csv", index=False)
    key = ["매수", "흐름", "거래량", "위치", "모임", "매도"]
    ahn_hits = D[(D.시장 == "AHNLAB") & (D.날짜 >= "2026-09-08") & (D.날짜 <= "2026-09-16")].groupby(key).pct.max()

    def table(g):
        a = g.groupby(key).agg(거래=("pct", "size"), 승률=("pct", lambda x: (x > 0).mean() * 100), 평균=("pct", "mean"), 중앙값=("pct", "median"))
        p = g.pivot_table(index=key, columns="기간", values="pct", aggfunc="mean")
        a = pd.concat([a, p], axis=1)
        a["세기간+"] = (p[["2020~21", "2022~23", "2024~"]] > 0).all(axis=1)
        a["큰거래1%뺀"] = g.groupby(key).pct.apply(lambda x: x.sort_values().iloc[: max(1, int(len(x) * 0.99))].mean())
        return a

    K = table(D[D.시장 == "KOSDAQ"])
    P = table(D[D.시장 == "KOSPI"])
    base = K.loc[("Y250 긴 노란 선", "큰 흐름↑", "상관없음", "상관없음", "상관없음", "사다리")]
    print(f"코스닥 {D[D.시장 == 'KOSDAQ'].종목.nunique()}종목 · 기준(긴 노란 선 2번+ & 큰 흐름 · 사다리) 거래 {base.거래:.0f} · 1회 {base.평균:+.2f}% · "
          f"{base['2020~21']:+.2f} / {base['2022~23']:+.2f} / {base['2024~']:+.2f}")
    ok = K[K["세기간+"] & (K.거래 >= 60)].copy()
    ok["코스피_평균"] = P.reindex(ok.index).평균
    ok["코스피_세기간+"] = P.reindex(ok.index)["세기간+"]
    ok["안랩9월"] = ahn_hits.reindex(ok.index).round(1)
    print(f"\n▶ 코스닥 세 기간 모두 플러스 & 거래 60+: {len(ok)}개 / {len(K)} — 큰 거래 1% 뺀 평균 순 상위 25")
    print(ok.sort_values("큰거래1%뺀", ascending=False).head(25).round(2).to_string())
    print("\n▶ 안랩 9/8~9/16에 신호가 난 조합 (그 거래 수익 %) — 코스닥 성적과 함께")
    h = K.reindex(ahn_hits.index)
    h["안랩"] = ahn_hits.round(1)
    print(h.sort_values("평균", ascending=False).head(25).round(2).to_string())


if __name__ == "__main__":
    main()
