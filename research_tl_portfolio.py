"""노란 추세선 매수를 순환 포트폴리오에 — 시장별(미국 중심) 포트폴리오 전체 비교 (2020-03~).

매수 후보 (종목별 일봉, 미래 정보 없음):
  지금 규칙 매수 · Y2 노란 선(2번+) 돌파 · Y2U +종목 흐름 상승(50>200) · Y2UV +거래량 1.5배 · Y3U 3번+ · Y2eU 딱 2번 + 흐름 상승
  · H20U 20일 최고가 돌파 + 흐름 상승 · H20UV +거래량 1.5배
매도: 지금 규칙 매도 · 연노랑 상승선 이탈 · 50일선 2일 이탈(MA50x2)
지수 필터: 각 시장 지금 규칙 그대로 · 칸 수 그대로 · 비용 그대로
기간: P1 2020-03~2021 · P2 2022~23 · P3 2024~ (세 기간 모두 연복리·샤프가 지금보다 좋은지)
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

PER = [("P1", "2020-03-01", "2022-01-01"), ("P2", "2022-01-01", "2024-01-01"), ("P3", "2024-01-01", "2027-01-01")]


def col_signals(o, h, l, c, v):
    """한 종목(NaN 빠진 구간)의 노란 선 신호들."""
    n = len(c)
    pc = np.r_[np.nan, c[:-1]]
    tr = np.fmax(np.fmax(h - l, np.abs(h - pc)), np.abs(l - pc))
    atr = pd.Series(tr).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean().to_numpy()
    dv, dt, _, _ = E.major_down_line(h, c, atr, 5, 250)
    K = 2 * float(np.nanmax(h))
    uv, _, _, _ = E.major_down_line(K - l, K - c, atr, 5, 250)
    uv = K - uv
    cs = pd.Series(c)
    up = (cs.rolling(50).mean() > cs.rolling(200).mean()).to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        brk = (c > dv) & (pc <= np.r_[np.nan, dv[:-1]])
        upx = (c < uv) & (pc >= np.r_[np.nan, uv[:-1]])
        volr = v / pd.Series(v).rolling(20, min_periods=10).mean().shift(1).to_numpy()
        vok = np.nan_to_num(volr) >= 1.5
        hh = pd.Series(h).rolling(20, min_periods=20).max().shift(1).to_numpy()
        hbrk = (c > hh) & (pc <= np.r_[np.nan, hh[:-1]])
    nz = lambda x: np.nan_to_num(np.asarray(x, float)).astype(bool)  # noqa: E731
    brk, upx, hbrk = nz(brk), nz(upx), nz(hbrk)
    return {"Y2": brk & (dt >= 2), "Y2U": brk & (dt >= 2) & up, "Y2UV": brk & (dt >= 2) & up & vok, "Y3U": brk & (dt >= 3) & up,
            "Y2eU": brk & (dt == 2) & up, "H20U": hbrk & up, "H20UV": hbrk & up & vok, "UPX": upx}


def main():
    pd.set_option("display.width", 260); pd.set_option("display.max_rows", 200)
    ind = SL.build_indicator_map()
    lab = SL.Lab(ind)
    rows = []
    for m, spec in ROTATION_RULES.items():
        p = lab.panel(m, "2020-03-01", "2026-12-31")
        cal, syms = p["cal"], p["syms"]
        T, N = len(cal), len(syms)
        keys = ["Y2", "Y2U", "Y2UV", "Y3U", "Y2eU", "H20U", "H20UV", "UPX"]
        arr = {k: np.zeros((T, N), bool) for k in keys}
        for j, s in enumerate(syms):
            d = ind[s]
            dd = pd.DataFrame({"date": d["date"].astype(str).to_numpy(), "o": d["open"].to_numpy(float), "h": d["high"].to_numpy(float),
                               "l": d["low"].to_numpy(float), "c": d["close"].to_numpy(float), "v": d["volume"].to_numpy(float)}).dropna(subset=["o", "h", "l", "c"])
            if len(dd) < 300:
                continue
            sig = col_signals(dd.o.to_numpy(), dd.h.to_numpy(), dd.l.to_numpy(), dd.c.to_numpy(), dd.v.to_numpy())
            pos = pd.Series(np.arange(T), index=cal)
            idx = pos.reindex(dd.date.to_numpy()).to_numpy()
            ok = ~np.isnan(idx)
            for k in keys:
                arr[k][idx[ok].astype(int), j] = sig[k][ok]
        SL.EXT.clear(); SL.EXT.update(arr)
        cur = SL.Cfg.parse(spec["rule"])
        reg = f"{cur.regime}@{cur.regime_def}" if cur.regime != "--" else "--"
        ents = [cur.entry] + [f"EXT:{k}" for k in keys if k != "UPX"]
        exits = [cur.exit, "EXT:UPX", "MA50x2"]
        for e in ents:
            for x in exits:
                rule = f"{e}|{x}|{reg}" if reg != "--" else f"{e}|{x}"
                try:
                    r = SL.simulate(p, SL.Cfg.parse(rule), spec["slots"], COST[m])["r"]
                except Exception as exc:  # noqa: BLE001
                    print("실패", rule, exc); continue
                a = SL.stats(r, p["ppy"])
                rec = dict(시장=m, 매수=e.replace("EXT:", ""), 매도=x.replace("EXT:", ""), 연=a["cagr"], 샤프=a["sharpe"], 낙폭=a["mdd"], 지금=(e == cur.entry and x == cur.exit))
                cal_ = pd.to_datetime(cal)
                for nm, s0, e0 in PER:
                    msk = np.asarray((cal_ >= s0) & (cal_ < e0))
                    st = SL.stats(r[msk], p["ppy"])
                    rec[f"{nm}_연"], rec[f"{nm}_샤프"] = st["cagr"], st["sharpe"]
                rows.append(rec)
        print(m, "완료", flush=True)
    D = pd.DataFrame(rows)
    D.to_csv(ROOT / "research_out" / "tl_portfolio.csv", index=False)
    for m, g in D.groupby("시장", sort=False):
        b = g[g.지금].iloc[0]
        g = g.copy()
        g["세기간 연↑"] = [all(r[f"{n}_연"] > b[f"{n}_연"] for n, _, _ in PER) for _, r in g.iterrows()]
        g["세기간 샤프↑"] = [all(r[f"{n}_샤프"] > b[f"{n}_샤프"] for n, _, _ in PER) for _, r in g.iterrows()]
        print(f"\n################ {m} (지금 규칙 {ROTATION_RULES[m]['rule']}) ################")
        print(g.sort_values("샤프", ascending=False).drop(columns="시장").round(2).to_string(index=False))


if __name__ == "__main__":
    main()
