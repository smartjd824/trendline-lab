"""1분봉 전략 후보 시험 — 코인 상위 5개(바이낸스 현물 1분봉 12개월) · 선물 3종목(쌓인 1분봉 약 4주).

공통: 신호 1분봉 마감 → 다음 1분봉 시가 진입. 큰 흐름 = 직전에 '완성된' 1시간봉 기준(종가 > 1시간 EMA50 & EMA50 상승) — 미래 정보 없음
전략
  S1 추세 돌파 N   : 큰 흐름 위 & 1분 종가 > 직전 N분 최고가 → 매수 · 손절 2×ATR(1분, 60) · 따라 올라가는 손절 3×ATR · 최대 240분
  S2 VWAP 되돌림   : 큰 흐름 위 & 최근 30분 VWAP 위 유지 & 저가가 VWAP(+0.1ATR)까지 내려왔다 종가 VWAP 위 양봉 → 매수 · 손절 1.5ATR · 목표 직전 60분 최고가(최소 1R) · 최대 120분
  S3 장 시작 범위 돌파 M : 미국 장 시작(뉴욕 09:30) 뒤 M분 범위 · 범위 고가 돌파 → 매수 · 손절 범위 저가 · 목표 범위 2배 · 16:00 청산 (하루 1번)
  S4 1분 과매도 반등 : 큰 흐름 위 & RSI(14) < 20 & 종가 < 볼린저(20, 2.5) 하단 → 매수 · 종가 > 20 EMA면 청산 · 손절 2ATR · 최대 30분
  S5 수축 뒤 돌파   : 볼린저(20,2) 폭이 최근 240분 하위 20% → 종가 > 상단 & 큰 흐름 위 → 매수 · 종가 < 20 EMA면 청산 · 손절 1.5ATR · 최대 120분
비용: 코인 한쪽 0.1%(현물 수수료) / 0.04%(선물·지정가 수준) · 선물 1틱씩 미끄러짐 + 마이크로 수수료
성과: R(손절 거리 1개 단위) · 앞 절반 / 뒤 절반 (둘 다 플러스여야 인정)
"""

from __future__ import annotations

import glob
import sys
import warnings
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import futures_engine.engine as E  # noqa: E402

COINS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "BNBUSDT"]
BIN = ROOT / "research_out" / "binance1m"


def load_coin(sym: str) -> pd.DataFrame:
    parts = []
    for f in sorted(glob.glob(str(BIN / f"{sym}-1m-*.zip"))):
        with zipfile.ZipFile(f) as z:
            with z.open(z.namelist()[0]) as fh:
                d = pd.read_csv(fh, header=None, usecols=[0, 1, 2, 3, 4, 5])
        parts.append(d)
    d = pd.concat(parts, ignore_index=True)
    d.columns = ["t", "open", "high", "low", "close", "volume"]
    t = d["t"].astype(np.int64)
    d["ts_utc"] = np.where(t > 10**14, t // 10**6, t // 1000)     # 2025년부터 마이크로초 표기
    return d.drop(columns="t").drop_duplicates("ts_utc").sort_values("ts_utc").reset_index(drop=True)


def load_fut(spec: dict, store: Path) -> pd.DataFrame:
    safe = spec["symbol"].replace("=", "_")
    raw = pd.read_csv(store / "continuous" / f"{safe}_1m.csv.gz")
    raw60 = pd.read_csv(store / "continuous" / f"{safe}_60m.csv")
    adj, _ = E.apply_rolls(raw[["ts_utc", "open", "high", "low", "close", "volume"]], E.detect_rolls(spec, raw60, store, []))
    return adj.sort_values("ts_utc").reset_index(drop=True)


def features(d: pd.DataFrame, session_start_utc_hour: int | None) -> dict:
    o, h, l, c, v = (d[k].to_numpy(float) for k in ("open", "high", "low", "close", "volume"))
    t = d["ts_utc"].to_numpy(np.int64)
    n = len(c)
    cs = pd.Series(c)
    pc = np.r_[c[0], c[:-1]]
    tr = np.fmax(np.fmax(h - l, np.abs(h - pc)), np.abs(l - pc))
    atr = pd.Series(tr).ewm(alpha=1 / 60, adjust=False, min_periods=30).mean().to_numpy()
    ema20 = cs.ewm(span=20, adjust=False).mean().to_numpy()
    d_ = cs.diff()
    g = d_.clip(lower=0).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    ls = (-d_).clip(lower=0).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    rsi = (100 - 100 / (1 + g / ls.replace(0, np.nan))).fillna(50).to_numpy()
    ma20, sd20 = cs.rolling(20).mean().to_numpy(), cs.rolling(20).std().to_numpy()
    # 1시간봉 큰 흐름 (완성된 시간봉만): 시간봉 종가·EMA50 → 다음 시간 동안 적용
    hr = t // 3600
    hdf = pd.DataFrame({"hr": hr, "c": c}).groupby("hr")["c"].last()
    hema = hdf.ewm(span=50, adjust=False).mean()
    hup = ((hdf > hema) & (hema > hema.shift(3))).shift(1)            # 직전 완성 시간봉 기준
    up = pd.Series(hr).map(hup).fillna(False).to_numpy().astype(bool)
    # VWAP (세션: 코인 UTC 0시 · 선물 뉴욕 18시)
    if session_start_utc_hour is None:
        sess = (t // 86400)
    else:
        et = pd.to_datetime(t, unit="s", utc=True).tz_convert("America/New_York")
        sess = ((et + pd.Timedelta(hours=6)).strftime("%Y%m%d")).astype(int).to_numpy()
    tp = (h + l + c) / 3
    vv = np.where(v > 0, v, 1.0)
    df_ = pd.DataFrame({"s": sess, "pv": tp * vv, "v": vv})
    vwap = (df_.groupby("s")["pv"].cumsum() / df_.groupby("s")["v"].cumsum()).to_numpy()
    et = pd.to_datetime(t, unit="s", utc=True).tz_convert("America/New_York")
    mins = (et.hour * 60 + et.minute).to_numpy()
    day = et.strftime("%Y%m%d").astype(int).to_numpy()
    return dict(o=o, h=h, l=l, c=c, t=t, atr=atr, ema20=ema20, rsi=rsi, ma20=ma20, sd20=sd20, up=up, vwap=vwap, mins=mins, day=day, n=n)


def sim(F: dict, sig: np.ndarray, stop_d: np.ndarray, tgt_d: np.ndarray | None, ex_sig: np.ndarray | None, max_hold: int,
        trail: float | None, cost: dict, force_exit: np.ndarray | None = None) -> list[tuple]:
    """롱. stop_d·tgt_d: 진입가 기준 거리(가격). 돌려주는 것: (진입 시각, R, 수익률%)"""
    o, h, l, c, atr = F["o"], F["h"], F["l"], F["c"], F["atr"]
    n = F["n"]
    out, nxt = [], 300
    for i in np.flatnonzero(sig[:-1]):
        if i < nxt or not np.isfinite(stop_d[i]) or stop_d[i] <= 0:
            continue
        ei, ep = i + 1, o[i + 1]
        sd = stop_d[i]
        stop = ep - sd
        tgt = ep + tgt_d[i] if tgt_d is not None and np.isfinite(tgt_d[i]) else np.inf
        hi = ep
        j, xp = ei, None
        while j < n:
            if l[j] <= stop:
                xp = min(o[j], stop) if j > ei else stop; break
            if h[j] >= tgt:
                xp = max(o[j], tgt) if j > ei else tgt; break
            hi = max(hi, h[j])
            if trail:
                stop = max(stop, hi - trail * atr[j])
            if j + 1 < n and ((ex_sig is not None and ex_sig[j]) or j - ei + 1 >= max_hold or (force_exit is not None and force_exit[j])):
                xp = o[j + 1]; j += 1; break
            j += 1
        if xp is None:
            xp, j = c[-1], n - 1
        if "tick" in cost:
            pts = xp - ep - 2 * cost["tick"]
            r = (pts - cost["comm_pts"]) / sd
            ret = (pts - cost["comm_pts"]) / ep * 100
        else:
            ret = (xp / ep - 1) - 2 * cost["frac"]
            r = ret * ep / sd
            ret *= 100
        out.append((int(F["t"][ei]), r, ret))
        nxt = j
    return out


def strategies(F: dict) -> dict:
    c, h, l, o, atr, up = F["c"], F["h"], F["l"], F["o"], F["atr"], F["up"]
    n = F["n"]
    S = {}
    for N in (30, 60, 120):
        hh = pd.Series(h).rolling(N).max().shift(1).to_numpy()
        S[f"S1 추세 돌파 {N}분"] = dict(sig=up & (c > hh), stop=2 * atr, tgt=None, ex=None, hold=240, trail=3.0)
    vw = F["vwap"]
    above = pd.Series((c > vw).astype(float)).rolling(30).min().shift(1).to_numpy() > 0
    hh60 = pd.Series(h).rolling(60).max().shift(1).to_numpy()
    s2 = up & above & (l <= vw + 0.1 * atr) & (c > vw) & (c > o)
    S["S2 VWAP 되돌림"] = dict(sig=s2, stop=1.5 * atr, tgt=np.maximum(hh60 - c, 1.5 * atr), ex=None, hold=120, trail=None)
    mins, day = F["mins"], F["day"]
    for M in (15, 30):
        in_rng = (mins >= 570) & (mins < 570 + M)
        dfr = pd.DataFrame({"d": day, "h": np.where(in_rng, h, np.nan), "l": np.where(in_rng, l, np.nan)})
        rh, rl = dfr.groupby("d")["h"].transform("max").to_numpy(), dfr.groupby("d")["l"].transform("min").to_numpy()
        after = (mins >= 570 + M) & (mins < 900)
        brk = after & (c > rh) & (np.r_[np.inf, c[:-1]] <= np.r_[np.inf, rh[:-1]])
        first = pd.Series(brk).groupby(day).cumsum().to_numpy() == 1
        sig = brk & first
        S[f"S3 장 시작 범위 돌파 {M}분"] = dict(sig=sig, stop=np.maximum(c - rl, 0.5 * atr), tgt=2 * (rh - rl), ex=None, hold=600, trail=None,
                                         force=(mins >= 959))
    bb_lo = F["ma20"] - 2.5 * F["sd20"]
    S["S4 1분 과매도 반등"] = dict(sig=up & (F["rsi"] < 20) & (c < bb_lo), stop=2 * atr, tgt=None, ex=c > F["ema20"], hold=30, trail=None)
    bw = 4 * F["sd20"] / F["ma20"]
    lowbw = pd.Series(bw).rolling(240).quantile(0.2).shift(1).to_numpy()
    squeeze = pd.Series((bw < lowbw).astype(float)).rolling(10).max().shift(1).to_numpy() > 0
    S["S5 수축 뒤 돌파"] = dict(sig=up & squeeze & (c > F["ma20"] + 2 * F["sd20"]), stop=1.5 * atr, tgt=None, ex=c < F["ema20"], hold=120, trail=None)
    for k in S:
        S[k]["sig"] = np.nan_to_num(S[k]["sig"].astype(float)).astype(bool)
    return S


def run_all(name: str, d: pd.DataFrame, costs: dict, session: int | None) -> list[dict]:
    F = features(d, session)
    S = strategies(F)
    mid = int(np.median(F["t"]))
    days = (F["t"][-1] - F["t"][0]) / 86400
    rows = []
    for sn, s in S.items():
        for cn, cost in costs.items():
            tr = sim(F, s["sig"], s["stop"], s["tgt"], s["ex"], s["hold"], s["trail"], cost, s.get("force"))
            if not tr:
                rows.append(dict(종목=name, 전략=sn, 비용=cn, 거래=0)); continue
            t = np.array([x[0] for x in tr]); r = np.array([x[1] for x in tr]); ret = np.array([x[2] for x in tr])
            a, b = t < mid, t >= mid
            cum = np.cumsum(r)
            rows.append(dict(종목=name, 전략=sn, 비용=cn, 거래=len(r), 하루거래=len(r) / days, 승률=(r > 0).mean() * 100, 평균R=r.mean(),
                             합R=r.sum(), 앞R=r[a].sum(), 뒤R=r[b].sum(), 앞평균R=r[a].mean() if a.any() else np.nan, 뒤평균R=r[b].mean() if b.any() else np.nan,
                             합수익률=ret.sum(), 최대손실R=float(np.max(np.maximum.accumulate(np.r_[0, cum]) - np.r_[0, cum]))))
    return rows


def main() -> None:
    pd.set_option("display.width", 280); pd.set_option("display.max_rows", 300)
    store = Path(sys.argv[1])
    rows = []
    for sym in COINS:
        d = load_coin(sym)
        print(f"{sym} {len(d):,}봉 {pd.to_datetime(d.ts_utc.iloc[0], unit='s'):%Y-%m-%d}~{pd.to_datetime(d.ts_utc.iloc[-1], unit='s'):%Y-%m-%d}", flush=True)
        rows += run_all(sym.replace("USDT", ""), d, {"현물 0.1%": dict(frac=0.001), "선물 0.04%": dict(frac=0.0004)}, None)
    for spec in E.FUTURES:
        d = load_fut(spec, store)
        print(f"{spec['code']} {len(d):,}봉 {pd.to_datetime(d.ts_utc.iloc[0], unit='s'):%Y-%m-%d}~{pd.to_datetime(d.ts_utc.iloc[-1], unit='s'):%Y-%m-%d}", flush=True)
        comm_pts = spec["comm_micro"] / spec["micro_tick_value"] * spec["tick"]
        rows += run_all(spec["code"], d, {"1틱+수수료": dict(tick=spec["tick"], comm_pts=comm_pts)}, 18)
    D = pd.DataFrame(rows)
    D.to_csv(ROOT / "research_out" / "strategies_1m.csv", index=False)
    cols = ["종목", "거래", "하루거래", "승률", "평균R", "합R", "앞R", "뒤R", "합수익률", "최대손실R"]
    for (sn), g in D.groupby("전략", sort=False):
        print(f"\n################ {sn} ################")
        for cn, gg in g.groupby("비용", sort=False):
            print(f"  ▶ 비용 {cn}")
            print(gg[cols].round(2).to_string(index=False))
    print("\n===== 앞·뒤 모두 플러스인 (종목·전략·비용) =====")
    ok = D[(D.앞R > 0) & (D.뒤R > 0) & (D.거래 >= 30)]
    print(ok[["종목", "전략", "비용", "거래", "하루거래", "승률", "평균R", "앞R", "뒤R", "합수익률"]].round(2).to_string(index=False))
    print("\n===== 전략별: 코인 5개 중 앞·뒤 모두 플러스인 개수 (비용별) · 선물 3개 중 =====")
    D["ok"] = (D.앞R > 0) & (D.뒤R > 0) & (D.거래 >= 30)
    D["군"] = np.where(D.종목.isin(["NQ", "GC", "CL"]), "선물", "코인")
    print(D.groupby(["전략", "군", "비용"]).ok.sum().unstack(["군", "비용"]).to_string())


if __name__ == "__main__":
    main()
