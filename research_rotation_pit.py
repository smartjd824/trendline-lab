"""순환 매매(현재 규칙)를 '그 당시' 거래대금 상위 N으로 재검증 — 포트폴리오 단위 (칸 수 · 비용 · 지수 거름망 그대로)
실행: python3 research_rotation_pit.py KOSPI | KOSDAQ | US
유니버스: 시장 전체(코스피 828 · 코스닥 1,759 · 미국 S&P500 등 523) 중 매달 첫 거래일 최근 60거래일 거래대금 중앙값 상위 N에 든 종목만 '새로 사기' 가능
        (이미 산 종목은 순위가 밀려도 규칙대로 매도) · 국내는 하루 ±31% 넘는 날(권리 변동) 뒤 1년간 사기 제외
비교: 지금 사이트 종목(지금 거래대금 상위로 고른 것)으로 돌린 같은 규칙
"""
from __future__ import annotations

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
import strategy_lab as SL  # noqa: E402
from config import ROTATION_RULES  # noqa: E402
from backend.rotation import COST  # noqa: E402

SRC = {"KOSPI": ("kospi_all/daily_2018.csv.gz", [80, 150, 300]), "KOSDAQ": ("kosdaq_all/daily_2018.csv.gz", [80, 300, 600]),
       "US": ("us_all/daily.csv.gz", [100, 150, 300])}
PER = [("P1", "2020-03-01", "2022-01-01"), ("P2", "2022-01-01", "2024-01-01"), ("P3", "2024-01-01", "2027-01-01")]
MEMBER = None
_orig = SL.build_signals


def _wrapped(f, cfg, regime):
    ent, ex = _orig(f, cfg, regime)
    if MEMBER is not None and np.shape(ent) == MEMBER.shape:
        ent = ent & MEMBER
    return ent, ex


SL.build_signals = _wrapped


def _ind(args):
    from backend.indicators import compute_indicator_frame
    code, g = args
    g = g.dropna(subset=["open", "high", "low", "close"]).reset_index(drop=True)
    if len(g) < 260 or (g.close <= 0).any():
        return code, None
    try:
        return code, compute_indicator_frame(g[["date", "open", "high", "low", "close", "volume"]])
    except Exception:  # noqa: BLE001
        return code, None


def run(p, cfg, slots, cost):
    r = SL.simulate(p, cfg, slots, cost)["r"]
    cal = pd.to_datetime(p["cal"])
    a = SL.stats(r, p["ppy"])
    rec = dict(연=a["cagr"], 샤프=a["sharpe"], 낙폭=a["mdd"])
    for nm, s0, e0 in PER:
        st = SL.stats(r[np.asarray((cal >= s0) & (cal < e0))], p["ppy"])
        rec[f"{nm}_연"] = st["cagr"]
    return rec


def main(mkt):
    global MEMBER
    pd.set_option("display.width", 230)
    f, Ns = SRC[mkt]
    D = pd.read_csv(ROOT / "research_out" / f)
    if "date" not in D.columns:
        D["date"] = pd.to_datetime(D.ts, unit="s").dt.strftime("%Y-%m-%d")
    D = D[["code", "date", "open", "high", "low", "close", "volume"]]
    site_ind = SL.build_indicator_map()
    with Pool(max(1, (os.cpu_count() or 2) - 1)) as pool:
        broad = {c: ind for c, ind in pool.imap_unordered(_ind, list(D.groupby("code")), chunksize=16) if ind is not None}
    print(f"{mkt} 시장 전체 지표 {len(broad)}종목", flush=True)
    spec = ROTATION_RULES[mkt]
    cfg = SL.Cfg.parse(spec["rule"])
    rows = []
    # 1) 지금 사이트 종목
    lab0 = SL.Lab(site_ind)
    p0 = lab0.panel(mkt, "2020-03-01", "2026-12-31")
    MEMBER = None
    rows.append(dict(범위=f"지금 사이트 종목 {len(p0['syms'])}", **run(p0, cfg, spec["slots"], COST[mkt])))
    # 2) 시장 전체 + 그 당시 상위 N
    idx_sym = SL.REGIME_INDEX[mkt]
    lab = SL.Lab({**broad, idx_sym: site_ind[idx_sym]})
    lab.by_mkt[mkt] = sorted(broad)
    p = lab.panel(mkt, "2020-03-01", "2026-12-31")
    cal, syms = p["cal"], p["syms"]
    D["val"] = D.close * D.volume
    V = D.pivot_table(index="date", columns="code", values="val").sort_index()
    med = V.rolling(60, min_periods=40).median()
    mf = pd.Series(V.index).groupby(pd.Series(V.index).str[:7]).first().values
    Rk = med.loc[mf].rank(axis=1, ascending=False, method="first").reindex(V.index).ffill().reindex(cal).ffill()
    C = D.pivot_table(index="date", columns="code", values="close").sort_index()
    O = D.pivot_table(index="date", columns="code", values="open").sort_index()
    if mkt != "US":
        jump = ((O / C.shift(1) - 1).abs() > 0.31) | ((C / C.shift(1) - 1).abs() > 0.31)
        bad = jump.astype(float).rolling(260, min_periods=1).max().reindex(cal).fillna(0).reindex(columns=syms).fillna(1).to_numpy() > 0
    else:
        bad = np.zeros((len(cal), len(syms)), bool)
    R = Rk.reindex(columns=syms).to_numpy()
    for N in Ns:
        MEMBER = np.nan_to_num(R <= N) .astype(bool) & ~bad
        rows.append(dict(범위=f"그 당시 상위 {N}", **run(p, cfg, spec["slots"], COST[mkt])))
    MEMBER = None
    print(f"\n▶ {mkt} 현재 규칙 {spec['rule']} · {spec['slots']}칸 (2020-03~)")
    print(pd.DataFrame(rows).round(2).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1])
