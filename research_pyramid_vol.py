"""피라미딩(이긴 포지션 추가 매수) · 변동성 비중 시험.

A. 주식·코인 순환 포트폴리오 (각 시장 현재 규칙, 2020-03~, 기간 P1 2020~21 · P2 2022~23 · P3 2024~)
   변동성 비중 IV (0.5~2배) · 피라미딩 +10%/+20% 오르면 반 칸 추가 · 둘 다
B. 선물 일봉 25년 (일봉 돌파 HH20/50일선 · 초기 반전 TLR) — 마이크로, 기간 2001~12 · 2013~19 · 2020~
   피라미딩: P1 +1R에 1계약 추가(손절 그대로) · P2 +1R 추가 + 손절을 본전으로 · P3 +1R·+2R 두 번 추가 + 본전 손절
   변동성 비중: 계약 수 = 목표 위험 ÷ (1.5ATR 달러) (최소 1) — 고정 1계약과 비교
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

PER = [("P1", "2020-03-01", "2022-01-01"), ("P2", "2022-01-01", "2024-01-01"), ("P3", "2024-01-01", "2027-01-01")]


def part_a() -> pd.DataFrame:
    from config import ROTATION_RULES
    from strategy_lab import Cfg, Lab, simulate, stats
    from backend.rotation import COST
    lab = Lab()
    V = [("지금 (같은 금액)", dict()), ("변동성 비중", dict(size="IV")), ("피라미딩 +10% 반 칸", dict(pyr=(0.10, 0.5))),
         ("피라미딩 +20% 반 칸", dict(pyr=(0.20, 0.5))), ("피라미딩 +20% 한 칸", dict(pyr=(0.20, 1.0))), ("변동성 비중 + 피라미딩 +20%", dict(size="IV", pyr=(0.20, 0.5)))]
    rows = []
    for m, spec in ROTATION_RULES.items():
        p = lab.panel(m, "2020-03-01", "2026-12-31")
        cal = pd.to_datetime(p["cal"])
        for nm, kw in V:
            sim = simulate(p, Cfg.parse(spec["rule"]), spec["slots"], COST[m], **kw)
            r = sim["r"]
            a = stats(r, p["ppy"])
            rec = dict(시장=m, 방식=nm, 연=a["cagr"], 샤프=a["sharpe"], 낙폭=a["mdd"], 투자비중=sim["expo"])
            for n, s0, e in PER:
                msk = np.asarray((cal >= s0) & (cal < e))
                st = stats(r[msk], p["ppy"])
                rec[f"{n}_연"], rec[f"{n}_샤프"] = st["cagr"], st["sharpe"]
            rows.append(rec)
        print("A", m, "완료", flush=True)
    return pd.DataFrame(rows)


def sim_pyr(D: dict, sig, ex, stop_mult: float, spec: dict, adds: tuple = (), be: bool = False):
    """롱. adds = 추가 매수 기준(R 배수) 목록. 돌려주는 것: (진입 시각, 합계 R(1계약 위험 기준), 달러(마이크로), 진입 시 1.5ATR 달러)"""
    o, h, l, c, atr = D["o"], D["h"], D["l"], D["c"], D["atr"]
    tick, mtv, comm = spec["tick"], spec["micro_tick_value"], spec["comm_micro"]
    n = len(c)
    out = []
    nxt = 400
    for i in np.flatnonzero(sig[:-1] & np.isfinite(atr[:-1])):
        if i < nxt:
            continue
        a = atr[i]
        R = 1.5 * a
        units = [o[i + 1]]
        stop = units[0] - stop_mult * a
        todo = list(adds)
        j, xp, st = i + 1, None, False
        while j < n:
            if j > i + 1 and o[j] <= stop:
                xp, st = o[j], True; break
            if l[j] <= stop:
                xp, st = stop, True; break
            if ex[j] and j + 1 < n:
                xp = o[j + 1]; j += 1; break
            if todo and j + 1 < n and c[j] >= units[0] + todo[0] * R:
                units.append(o[j + 1]); todo.pop(0)
                if be:
                    stop = max(stop, units[0])
            j += 1
        if xp is None:
            xp, j = c[-1], n - 1
        pts = sum(xp - u - (2 + st) * tick for u in units)
        out.append((int(D["t"][i + 1]), pts / R, pts / tick * mtv - comm * len(units), R / tick * mtv, len(units)))
        nxt = j
    return out


def part_b() -> pd.DataFrame:
    import futures_engine.engine as E
    from research_tlma_search import TEST, TRAIN, VAL, build
    STR = {"일봉 돌파": ("HH20", (), "XM50", 1.5), "초기 반전": ("XM20", ("UD180", "AM40"), "XL180", 4.0)}
    PY = {"그대로": ((), False), "P1 +1R 추가": ((1.0,), False), "P2 +1R 추가·본전 손절": ((1.0,), True), "P3 +1R·+2R 추가·본전 손절": ((1.0, 2.0), True)}
    data = {}
    for spec in E.FUTURES:
        if spec["code"] == "CL":
            continue
        df = E.yahoo_history(spec["symbol"], "max", "1d").iloc[:-1].reset_index(drop=True)
        data[spec["code"]] = (spec, build(df))
    rows = []
    for sn, (tg, cc, ex, stp) in STR.items():
        trades = {}
        for pn, (adds, be) in PY.items():
            allt = []
            for code, (spec, D) in data.items():
                s = D["T"][tg].copy()
                for cn in cc:
                    s &= D["C"][cn]
                for t, r, usd, risk_usd, nu in sim_pyr(D, s, D["X"][ex], stp, spec, adds, be):
                    allt.append((t, code, r, usd, risk_usd, nu))
            trades[pn] = sorted(allt)
        tgt = np.median([x[4] for x in trades["그대로"]])           # 목표 위험 = 1.5ATR 달러의 중앙값
        for pn, tl in trades.items():
            for sizing in ("고정 1계약", "변동성 비중"):
                if sizing == "변동성 비중" and pn != "그대로":
                    continue
                t = np.array([x[0] for x in tl]); r = np.array([x[2] for x in tl]); usd = np.array([x[3] for x in tl])
                if sizing == "변동성 비중":
                    q = np.maximum(1, np.round(tgt / np.array([x[4] for x in tl])))
                    usd = usd * q
                rec = dict(전략=sn, 방식=pn if sizing == "고정 1계약" else "변동성 비중 (계약 수 = 목표위험÷1.5ATR)", 거래=len(r),
                           추가계약평균=np.mean([x[5] for x in tl]) - 1)
                for nm, (a, b) in (("2001~12", TRAIN), ("2013~19", VAL), ("2020~", TEST)):
                    m = (t >= a) & (t < b)
                    rec[f"{nm}_R"] = r[m].sum() if sizing == "고정 1계약" else np.nan
                    rec[f"{nm}_$"] = usd[m].sum()
                cum = np.cumsum(usd)
                rec["전체_$"] = usd.sum()
                rec["최대손실_$"] = float(np.max(np.maximum.accumulate(np.r_[0, cum]) - np.r_[0, cum]))
                rec["손익÷최대손실"] = rec["전체_$"] / rec["최대손실_$"] if rec["최대손실_$"] else np.nan
                rows.append(rec)
        print("B", sn, "완료", flush=True)
    return pd.DataFrame(rows)


def main() -> None:
    pd.set_option("display.width", 280); pd.set_option("display.max_rows", 200)
    A = part_a()
    A.to_csv(ROOT / "research_out" / "pyramid_vol_stocks.csv", index=False)
    print("\n################ A. 주식·코인 순환 포트폴리오 (현재 규칙) ################  ✅ 세 기간 모두 샤프↑ · 📈 세 기간 모두 연복리↑")
    for m, g in A.groupby("시장", sort=False):
        b = g.iloc[0]
        g = g.copy()
        g["세기간"] = [("✅" if all(r[f"{n}_샤프"] > b[f"{n}_샤프"] for n, _, _ in PER) else "") + ("📈" if all(r[f"{n}_연"] > b[f"{n}_연"] for n, _, _ in PER) else "")
                     for _, r in g.iterrows()]
        print(f"\n▶ {m}")
        print(g.drop(columns="시장").round(2).to_string(index=False))
    B = part_b()
    B.to_csv(ROOT / "research_out" / "pyramid_vol_futures.csv", index=False)
    print("\n################ B. 선물 일봉 25년 (나스닥·금, 마이크로) ################")
    print(B.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
