"""노란 선 '닿은 횟수'별 정확한 비교 — 딱 2번 · 딱 3번 · 4번 이상 (+ 큰 흐름 상승 거름망). 선물 롱.
1시간봉 2년 (사다리 매도) · 일봉 25년 (연노랑 상승선 이탈 매도). 각 신호를 따로 시뮬레이션 (같은 시점 다른 선과 섞지 않음)."""
from __future__ import annotations
import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import futures_engine.engine as E
from research_futures_short import mirror
from research_short_grid import features as sgf, sim_short
from research_tlma_search import sim
from research_tl_more import lines, daily_context, sh, STORE, TS
CFG = {"1시간봉": dict(k=12, L=480, warm=1000, brk=(50, 100), long=1000, month=480, time=48, eras=[("앞", 0, TS("2025-12-01")), ("뒤", TS("2025-12-01"), 10**12)]),
       "일봉": dict(k=5, L=250, warm=250, brk=(20, 55), long=200, month=21, time=10, eras=[("2001~12", 0, TS("2013-01-01")), ("2013~19", TS("2013-01-01"), TS("2020-01-01")), ("2020~", TS("2020-01-01"), 10**12)])}
rows = []
for tfn, cf in CFG.items():
    for spec in E.FUTURES:
        if tfn == "1시간봉":
            raw = pd.read_csv(STORE / "continuous" / f"{spec['symbol'].replace('=', '_')}_60m.csv")
            df, _ = E.apply_rolls(raw[["ts_utc", "open", "high", "low", "close"]], E.detect_rolls(spec, raw, STORE, [])); df = df.reset_index(drop=True)
            up = daily_context(spec, df["ts_utc"].to_numpy())[0]
        else:
            df = E.yahoo_history(spec["symbol"], "max", "1d").iloc[:-1].reset_index(drop=True)
            c_ = df["close"]; up = np.nan_to_num((c_.rolling(50).mean() > c_.rolling(200).mean()).shift(1).to_numpy().astype(float)).astype(bool)
        h, l, c, atr, dv, dt, ds, uv = lines(df, cf["k"], cf["L"])
        pc = sh(c)
        with np.errstate(invalid="ignore"):
            brk = np.nan_to_num(((c > dv) & (pc <= sh(dv))).astype(float)).astype(bool)
            exup = np.nan_to_num(((c < uv) & (pc >= sh(uv))).astype(float)).astype(bool)
        Fm = sgf(mirror(df).reset_index(drop=True), cf)
        D = dict(o=df.open.to_numpy(float), l=l, c=c, atr=atr, t=df.ts_utc.to_numpy(np.int64))
        groups = {"딱 2번": dt == 2, "딱 3번": dt == 3, "4번 이상": dt >= 4, "2번 이상(전체)": dt >= 2, "3번 이상": dt >= 3}
        for gn, gm in groups.items():
            for flt, fm in (("거름망 없음", np.ones(len(c), bool)), ("큰 흐름 상승만", up)):
                sig = brk & gm & fm
                if tfn == "1시간봉":
                    trs = sim_short(Fm, sig, "LADF", spec, cf); t = np.array([x["t"] for x in trs]); r = np.array([x["r"] for x in trs])
                else:
                    t, r = sim(D, sig, exup, 1.5, spec)
                rec = dict(봉=tfn, 종목=spec["code"], 닿음=gn, 거름망=flt, 거래=len(r), 승=int((r > 0).sum()), R=r.sum())
                for nm, a, b in cf["eras"]:
                    m = (t >= a) & (t < b) if len(t) else np.array([], bool); rec[nm] = r[m].sum() if len(r) else 0.0
                rows.append(rec)
        print(tfn, spec["code"], "완료", flush=True)
Dd = pd.DataFrame(rows); Dd.to_csv(ROOT / "research_out" / "tl_touch.csv", index=False)
pd.set_option("display.width", 260)
order = ["딱 2번", "딱 3번", "4번 이상", "2번 이상(전체)", "3번 이상"]
for tfn, cf in CFG.items():
    en = [e[0] for e in cf["eras"]]; g = Dd[Dd.봉 == tfn]
    a = g.groupby(["거름망", "닿음"]).agg(거래=("거래", "sum"), 승=("승", "sum"), R=("R", "sum"), 플러스종목=("R", lambda x: int((x > 0).sum())), **{e: (e, "sum") for e in en}).reset_index()
    a["승률"] = a.승 / a.거래 * 100; a["평균R"] = a.R / a.거래
    a["닿음"] = pd.Categorical(a.닿음, order); a = a.sort_values(["거름망", "닿음"])
    print(f"\n######## {tfn} (3종목 합) ########"); print(a.drop(columns="승").round(2).to_string(index=False))
    p = g.pivot_table(index=["거름망", "닿음"], columns="종목", values="R").round(1)
    print("  종목별 R:"); print(p.to_string())
