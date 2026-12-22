"""60선 상승 전환 조건을 순환 포트폴리오로 — 시장별 현재 규칙과 비교 (2020-03~, 칸 수·비용·지수 거름망 그대로)
매수(EXT): A 노란 선(2번+) 돌파 & 50>200 / + 60선 상승 전환 / A+B(+5>20>40 전환 5봉 안) & 50>200 & 60선 전환 / 기울기 정배열 변형
매도: 현재 규칙 매도 · 사다리 10-30-60(LAD_10_30_60) · MA50x2
기간: P1 2020-03~21 · P2 2022~23 · P3 2024~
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
import strategy_lab as SL  # noqa: E402
from config import ROTATION_RULES  # noqa: E402
from backend.rotation import COST  # noqa: E402
from research_tl_portfolio import PER  # noqa: E402


def sh(a, k=1):
    return np.r_[np.full(k, np.nan), a[:-k]]


def roll(x, n):
    return pd.Series(np.asarray(x, float)).rolling(n, min_periods=1).max().to_numpy() > 0


def col_signals(o, h, l, c):
    pc = sh(c)
    atr = pd.Series(np.fmax(np.fmax(h - l, np.abs(h - pc)), np.abs(l - pc))).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean().to_numpy()
    cs = pd.Series(c)
    m = {w: cs.rolling(w).mean().to_numpy() for w in (5, 20, 40, 50, 60, 200)}
    nz = lambda x: np.nan_to_num(np.asarray(x, float)).astype(bool)  # noqa: E731
    with np.errstate(invalid="ignore", divide="ignore"):
        s20 = (m[20] / sh(m[20], 5) - 1) * 100
        s60 = (m[60] / sh(m[60], 5) - 1) * 100
        t60 = nz(s60 > 0) & roll(nz(s60 < 0), 20)
        stk = nz((s20 > s60) & (s60 > 0))
        reg = nz(m[50] > m[200])
        al = nz((m[5] > m[20]) & (m[20] > m[40]))
        B = al & ~sh(al.astype(float)).astype(bool)
        dv, dt, _, _ = E.major_down_line(h, c, atr, 5, 250)
        A = nz((c > dv) & (pc <= sh(dv)) & (dt >= 2))
    AB = (A & roll(B, 6)) | (B & roll(A, 6))
    return {"A·흐름": A & reg, "A·흐름·60전환": A & reg & t60, "A·흐름·기울기정배열": A & reg & stk,
            "AB·흐름": AB & reg, "AB·흐름·60전환": AB & reg & t60, "A·흐름·(60전환|정배열)": A & reg & (t60 | stk)}


def main():
    pd.set_option("display.width", 260); pd.set_option("display.max_rows", 200)
    ind = SL.build_indicator_map()
    lab = SL.Lab(ind)
    rows = []
    for mkt in ("KOSPI", "KOSDAQ", "US"):
        spec = ROTATION_RULES[mkt]
        p = lab.panel(mkt, "2020-03-01", "2026-12-31")
        cal, syms = p["cal"], p["syms"]
        T, N = len(cal), len(syms)
        keys = list(col_signals(np.ones(10), np.ones(10), np.ones(10), np.ones(10)).keys())
        arr = {k: np.zeros((T, N), bool) for k in keys}
        pos = pd.Series(np.arange(T), index=cal)
        for j, s in enumerate(syms):
            d = ind[s]
            dd = pd.DataFrame({"date": d["date"].astype(str).to_numpy(), "o": d["open"].to_numpy(float), "h": d["high"].to_numpy(float),
                               "l": d["low"].to_numpy(float), "c": d["close"].to_numpy(float)}).dropna(subset=["o", "h", "l", "c"])
            if len(dd) < 300:
                continue
            sig = col_signals(dd.o.to_numpy(), dd.h.to_numpy(), dd.l.to_numpy(), dd.c.to_numpy())
            idx = pos.reindex(dd.date.to_numpy()).to_numpy()
            ok = ~np.isnan(idx)
            for k in keys:
                arr[k][idx[ok].astype(int), j] = sig[k][ok]
        SL.EXT.clear(); SL.EXT.update(arr)
        cur = SL.Cfg.parse(spec["rule"])
        reg = f"{cur.regime}@{cur.regime_def}" if cur.regime != "--" else "--"
        cands = [(cur.entry, cur.exit, True)] + [(f"EXT:{k}", x, False) for k in keys for x in (cur.exit, "LAD_10_30_60", "MA50x2")]
        for e, x, is_cur in cands:
            rule = f"{e}|{x}|{reg}" if reg != "--" else f"{e}|{x}"
            try:
                r = SL.simulate(p, SL.Cfg.parse(rule), spec["slots"], COST[mkt])["r"]
            except Exception as exc:  # noqa: BLE001
                print("실패", rule, exc); continue
            a = SL.stats(r, p["ppy"])
            rec = dict(시장=mkt, 매수=e.replace("EXT:", ""), 매도=x, 지금=is_cur, 연=a["cagr"], 샤프=a["sharpe"], 낙폭=a["mdd"])
            cal_ = pd.to_datetime(cal)
            for nm, s0, e0 in PER:
                st = SL.stats(r[np.asarray((cal_ >= s0) & (cal_ < e0))], p["ppy"])
                rec[f"{nm}_연"], rec[f"{nm}_샤프"] = st["cagr"], st["sharpe"]
            rows.append(rec)
        print(mkt, "완료", flush=True)
    D = pd.DataFrame(rows)
    D.to_csv(ROOT / "research_out" / "slope_portfolio.csv", index=False)
    for m, g in D.groupby("시장", sort=False):
        b = g[g.지금].iloc[0]
        g = g.copy()
        g["세기간 샤프↑"] = [all(r[f"{n}_샤프"] > b[f"{n}_샤프"] for n, _, _ in PER) for _, r in g.iterrows()]
        g["세기간 연↑"] = [all(r[f"{n}_연"] > b[f"{n}_연"] for n, _, _ in PER) for _, r in g.iterrows()]
        print(f"\n################ {m} (지금 규칙 {ROTATION_RULES[m]['rule']}) — 샤프 순")
        print(g.sort_values("샤프", ascending=False).drop(columns="시장").round(2).to_string(index=False))


if __name__ == "__main__":
    main()
