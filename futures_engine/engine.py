"""선물 1시간봉 규칙 엔진.

연구(선물_분봉/research)로 정한 규칙:
  매수  : 20일선 기울기(3봉 변화/ATR) 상승 전환 + 종가 > 200일선 + 200일선 10봉 변화 ≥ 0 + RSI ≥ 50
          → 신호 봉 다음 봉 시가 매수, 처음 손절 = 1.5 × ATR
  매도  : 금·나스닥 = 2계약 반반 → 기울기 꺾이면 절반, 종가 200일선 아래면 나머지
          크루드 오일 = 기울기 꺾이면 전부
  공통  : 신호는 '완성된 봉'으로만 판단, 월물 교체 가격 틈 보정, 비용(미끄러짐 1틱씩 + 손절 1틱 + 왕복 수수료)
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yfinance as yf

logging.getLogger("yfinance").setLevel(logging.CRITICAL)

SLIP = 1.0
STOP_SLIP = 1.0
M200_TOL = 0.0   # 200일선 10봉 변화가 이 값(%) 이상이면 '평평 또는 상승' (12-02 비교: −0.05%·−0.10%로 넓히면 1회 성적이 떨어져 0% 유지)
KST_OFFSET = 9 * 3600

FUTURES: list[dict[str, Any]] = [
    dict(symbol="NQ=F", code="NQ", micro="MNQ", name="나스닥 100", icon="📈", tick=0.25, tick_value=5.0,
         micro_tick_value=0.5, comm_std=4.5, comm_micro=1.3, decimals=2, root="NQ", suffix=".CME",
         months=[3, 6, 9, 12], exit_mode="half"),
    dict(symbol="GC=F", code="GC", micro="MGC", name="금", icon="🥇", tick=0.1, tick_value=10.0,
         micro_tick_value=1.0, comm_std=5.0, comm_micro=1.5, decimals=1, root="GC", suffix=".CMX",
         months=[2, 4, 6, 8, 10, 12], exit_mode="half"),
    dict(symbol="CL=F", code="CL", micro="MCL", name="크루드 오일", icon="🛢️", tick=0.01, tick_value=10.0,
         micro_tick_value=1.0, comm_std=5.0, comm_micro=1.5, decimals=2, root="CL", suffix=".NYM",
         months=list(range(1, 13)), exit_mode="all"),
]
SPEC = {f["symbol"]: f for f in FUTURES}
MONTH_CODES = "FGHJKMNQUVXZ"


# ------------------------------------------------------------------ 시세
def yahoo_history(ticker: str, period: str, interval: str) -> pd.DataFrame:
    try:
        raw = yf.Ticker(ticker).history(period=period, interval=interval, auto_adjust=False, actions=False)
    except Exception:
        return pd.DataFrame()
    if raw is None or raw.empty:
        return pd.DataFrame()
    df = raw.rename(columns=str.lower)[["open", "high", "low", "close", "volume"]].dropna(subset=["open", "high", "low", "close"])
    df = df[(df["close"] > 0) & (df["open"] > 0)]
    idx = pd.DatetimeIndex(df.index)
    idx = idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")
    out = pd.DataFrame({"ts_utc": idx.as_unit("s").asi8.astype(np.int64),
                        **{c: df[c].to_numpy(float) for c in ("open", "high", "low", "close")},
                        "volume": df["volume"].fillna(0).to_numpy(float)})
    return out.drop_duplicates("ts_utc", keep="last").sort_values("ts_utc").reset_index(drop=True)


def merge_store(path: Path, fresh: pd.DataFrame, limit: int = 20000) -> pd.DataFrame:
    path.parent.mkdir(parents=True, exist_ok=True)
    old = pd.read_csv(path) if path.exists() else pd.DataFrame()
    if fresh is None or fresh.empty:
        return old
    both = pd.concat([old, fresh], ignore_index=True) if not old.empty else fresh
    both = both.drop_duplicates("ts_utc", keep="last").sort_values("ts_utc").reset_index(drop=True).iloc[-limit:]
    both.to_csv(path, index=False)
    return both


# ------------------------------------------------------------------ 월물 교체 보정
def _contracts(spec: dict, today: dt.date) -> list[str]:
    out = []
    for k in range(-3, 7):
        m0 = today.month - 1 + k
        y, m = today.year + m0 // 12, m0 % 12 + 1
        if m in spec["months"]:
            out.append(f"{spec['root']}{MONTH_CODES[m - 1]}{y % 100:02d}{spec['suffix']}")
    return out


def _third_friday(y: int, m: int) -> dt.date:
    d = dt.date(y, m, 15)
    return d + dt.timedelta((4 - d.weekday()) % 7)


def _in_roll_window(root: str, d: dt.date) -> bool:
    if root == "NQ":
        if d.month not in (3, 6, 9, 12):
            return False
        f = _third_friday(d.year, d.month)
        return f - dt.timedelta(9) <= d <= f + dt.timedelta(1)
    if root == "CL":
        return 14 <= d.day <= 26
    if root == "GC":
        if d.month not in (1, 3, 5, 7, 9, 11):
            return False
        last = dt.date(d.year + (d.month == 12), d.month % 12 + 1, 1) - dt.timedelta(1)
        return last - dt.timedelta(9) <= d <= last
    return False


def detect_rolls(spec: dict, f60: pd.DataFrame, store: Path, prev_events: list[dict]) -> list[dict]:
    """정확한 감지(개별 월물과 가격 대조) + 오래된 구간은 추정(교체 시기 + 4ATR 이상 틈, 주말 제외)."""
    cols = {}
    for tk in _contracts(spec, dt.date.today()):
        st = merge_store(store / "contracts" / f"{tk.replace('.', '_')}_60m.csv", yahoo_history(tk, "60d", "60m"))
        if not st.empty:
            cols[tk] = st.set_index("ts_utc")["close"]
    for p in (store / "contracts").glob(f"{spec['root']}*_60m.csv"):
        tk = p.stem.replace("_60m", "").replace("_", ".")
        if tk not in cols:
            try:
                cols[tk] = pd.read_csv(p).set_index("ts_utc")["close"]
            except Exception:
                pass
    exact, cov = [], None
    if cols:
        f = f60.set_index("ts_utc")["close"]
        M = pd.DataFrame(cols).reindex(f.index)
        diff = M.sub(f, axis=0).abs().div(f, axis=0).dropna(how="all")
        if not diff.empty:
            best = diff.idxmin(axis=1)[diff.min(axis=1) <= 0.0003]
            if not best.empty:
                cov = int(best.index[0])
                lab, ts = best.to_numpy(), best.index.to_numpy()
                for i in range(1, len(lab)):
                    a, b = lab[i - 1], lab[i]
                    if a == b or not all(lab[j] == b for j in range(i, min(i + 3, len(lab)))):
                        continue
                    tp = int(ts[i - 1])
                    pa, pb = M.at[tp, a], M.at[tp, b]
                    if np.isfinite(pa) and np.isfinite(pb):
                        exact.append(dict(ts_utc=int(ts[i]), spread=float(pb - pa), method="exact", src=f"{a}→{b}"))
    keep = {e["ts_utc"]: e for e in prev_events if e.get("method") == "exact"}
    for e in exact:
        if not any(abs(e["ts_utc"] - t) < 6 * 3600 for t in keep):
            keep[e["ts_utc"]] = e
    exact_all = sorted(keep.values(), key=lambda e: e["ts_utc"])
    starts = ([cov] if cov else []) + [e["ts_utc"] for e in exact_all]
    bound = min(starts) if starts else None
    df = f60 if bound is None else f60[f60["ts_utc"] < bound]
    est = []
    if len(df) > 30:
        o, c = df["open"].to_numpy(), df["close"].to_numpy()
        rng = pd.Series(df["high"].to_numpy() - df["low"].to_numpy()).rolling(14).mean().to_numpy()
        ts = df["ts_utc"].to_numpy()
        et = pd.to_datetime(ts, unit="s", utc=True).tz_convert("America/New_York")
        cand: dict[str, tuple[float, int]] = {}
        for i in range(15, len(df)):
            if not np.isfinite(rng[i - 1]) or rng[i - 1] <= 0 or ts[i] - ts[i - 1] >= 86400:
                continue
            rel = abs(o[i] - c[i - 1]) / rng[i - 1]
            d = et[i].date()
            if rel >= 4 and _in_roll_window(spec["root"], d):
                k = f"{d.year}-{d.month}"
                if k not in cand or rel > cand[k][0]:
                    cand[k] = (rel, i)
        est = [dict(ts_utc=int(ts[i]), spread=float(o[i] - c[i - 1]), method="estimate", src="") for _, i in cand.values()]
    return sorted(exact_all + est, key=lambda e: e["ts_utc"])


def apply_rolls(raw: pd.DataFrame, events: list[dict]) -> tuple[pd.DataFrame, list[dict]]:
    if raw.empty or not events:
        return raw, []
    df = raw.copy()
    ts, o, c = df["ts_utc"].to_numpy(), df["open"].to_numpy(), df["close"].to_numpy()
    shift = np.zeros(len(df))
    applied = []
    for e in events:
        t = e["ts_utc"]
        if t <= ts[0] or t > ts[-1] + 3600:
            continue
        win = np.where((ts >= t - 3600) & (ts <= t + 3600))[0]
        win = win[win > 0]
        if win.size:
            k = int(win[np.argmax(np.abs(o[win] - c[win - 1]))])
        else:
            after = np.where(ts >= t)[0]
            if not after.size:
                continue
            k = int(after[0])
        shift[:k] += e["spread"]
        applied.append(e)
    for col in ("open", "high", "low", "close"):
        df[col] = df[col].to_numpy() + shift
    if (df[["open", "high", "low", "close"]] <= 0).any().any():
        return raw, []
    return df, applied


# ------------------------------------------------------------------ 지표
def indicators(df: pd.DataFrame, seconds: int) -> pd.DataFrame:
    out = df.copy().reset_index(drop=True)
    c = out["close"]
    for w in (20, 60, 200):
        out[f"ma{w}"] = c.rolling(w, min_periods=w).mean()
    pc = c.shift(1)
    tr = pd.concat([out["high"] - out["low"], (out["high"] - pc).abs(), (out["low"] - pc).abs()], axis=1).max(axis=1)
    out["atr"] = tr.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    d = c.diff()
    g = d.clip(lower=0).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    l_ = (-d).clip(lower=0).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    out["rsi"] = np.where(l_ > 0, 100 - 100 / (1 + g / l_.replace(0, np.nan)), np.where(g > 0, 100.0, 50.0))
    out.loc[:13, "rsi"] = np.nan
    out["s20"] = (out["ma20"] - out["ma20"].shift(3)) / out["atr"]
    out["m200chg"] = (out["ma200"] / out["ma200"].shift(10) - 1) * 100
    et = pd.to_datetime(out["ts_utc"], unit="s", utc=True).dt.tz_convert("America/New_York")
    out["session"] = (et + pd.Timedelta(hours=6)).dt.strftime("%Y-%m-%d")   # CME 거래일 (뉴욕 18시 시작)
    out["time_kst"] = pd.to_datetime(out["ts_utc"] + KST_OFFSET, unit="s").dt.strftime("%m-%d %H:%M")
    out["complete"] = (out["ts_utc"] + seconds) <= time.time()
    return out


def fit_line(vals: np.ndarray, end_excl: int, window: int, kind: str):
    """직전 window봉 바깥 접선 (현재 봉 제외). (p1, p2, 기울기, 현재 봉 위치 값)"""
    start = max(0, end_excl - window)
    eff = end_excl - start
    min_span = max(6, int(eff * 0.15))
    if eff <= min_span + 2:
        return None
    seg = vals[start:end_excl - min_span]
    if seg.size == 0:
        return None
    p1 = start + int(np.argmax(seg) if kind == "upper" else np.argmin(seg))
    rs = p1 + min_span
    if rs >= end_excl:
        return None
    dx = np.arange(min_span, end_excl - p1, dtype=float)
    slopes = (vals[rs:end_excl] - vals[p1]) / dx
    k = int(np.argmax(slopes) if kind == "upper" else np.argmin(slopes))
    slope = float(slopes[k])
    return p1, rs + k, slope, float(vals[p1] + slope * (end_excl - p1))


# ------------------------------------------------------------------ 규칙 실행 (과거 전체를 다시 계산 → 현재 상태·사건)
def run_rules(df: pd.DataFrame, spec: dict) -> dict[str, Any]:
    d = df[df["complete"]].reset_index(drop=True)
    o, h, l, c = (d[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    ma200, atr, s20, rsi, m200 = (d[k].to_numpy(float) for k in ("ma200", "atr", "s20", "rsi", "m200chg"))
    ts = d["ts_utc"].to_numpy(np.int64)
    s20p = np.r_[np.nan, s20[:-1]]
    ok = np.isfinite(ma200) & np.isfinite(s20) & np.isfinite(s20p) & np.isfinite(rsi) & np.isfinite(m200)
    buy = ok & (s20p <= 0) & (s20 > 0) & (c > ma200) & (m200 >= M200_TOL) & (rsi >= 50)
    cp = np.r_[np.nan, c[:-1]]
    NEAR = 0.05
    # 임박 조건 (보유 상태에 따라 하나만 사용)
    near_buy = ok & (c > ma200) & (m200 >= M200_TOL) & (s20 < 0) & (s20 > -NEAR) & (s20 > s20p) & (rsi >= 45)
    near_sell = ok & (s20 > 0) & (s20 < NEAR) & (s20 < s20p)
    near_rest = ok & (c > ma200) & ((c - ma200) < 0.5 * atr) & (c < cp)
    was_near = {"BUY_NEAR": False, "SELL_NEAR": False, "REST_NEAR": False}
    half = spec["exit_mode"] == "half"
    tick, tv, mtv = spec["tick"], spec["tick_value"], spec["micro_tick_value"]
    n = len(c)
    events: list[dict] = []
    trades: list[dict] = []
    pos = None   # dict(units=[...], entry, stop, risk, ei)

    def ev(i, kind, text, price):
        e = dict(ts=int(ts[i]), bar_kst=d["time_kst"].iat[i], kind=kind, text=text, price=round(float(price), spec["decimals"]))
        if kind == "BUY" and np.isfinite(atr[i]):
            # 눌림 매수 참고가: 기준가 − 0.25 ATR (2시간 안에 안 오면 시장가) — 5분봉 60일 시험에서 약간 유리
            e["pullback"] = round(float(price) - 0.25 * float(atr[i]), spec["decimals"])
        events.append(e)

    def close_unit(u, px, stop_hit, j):
        slip = 2 * SLIP + (STOP_SLIP if stop_hit else 0)
        ticks = (px - pos["entry"]) / tick - slip
        u.update(open=False, exit=px, exit_ts=int(ts[j]),
                 r=(ticks * tv - spec["comm_std"]) / (pos["risk"] / tick * tv),
                 micro=ticks * mtv - spec["comm_micro"])

    i = 205
    pending_buy = None
    while i < n:
        if pos is None:
            if pending_buy is not None:
                sig_i = pending_buy
                pending_buy = None
                risk = max((atr[sig_i] if np.isfinite(atr[sig_i]) else o[i] * 0.01) * 1.5, tick * 5)
                units = [dict(name="A", open=True), dict(name="B", open=True)] if half else [dict(name="A", open=True)]
                pos = dict(units=units, entry=o[i], stop=o[i] - risk, risk=risk, ei=i, entry_ts=int(ts[i]), exits={})
                was_near.update(SELL_NEAR=False, REST_NEAR=False)
            elif buy[i]:
                pending_buy = i
                ev(i, "BUY", "20일선 기울기 상승 전환 (200일선 위·상승, RSI ≥ 50) → 다음 봉 시가 매수", c[i])
                was_near.update(BUY_NEAR=False)
                i += 1
                continue
            else:
                if near_buy[i] and not was_near["BUY_NEAR"]:
                    ev(i, "BUY_NEAR", f"20일선 기울기({s20[i]:+.3f})가 0 바로 아래에서 올라오는 중 → 0을 넘으면 매수 신호", c[i])
                was_near["BUY_NEAR"] = bool(near_buy[i])
                i += 1
                continue
        # 보유 중
        p = pos
        if p.get("pending_exit"):
            for u in p["units"]:
                if u["open"] and u["name"] in p["pending_exit"]:
                    close_unit(u, o[i], False, i)
            p["pending_exit"] = None
        stop_hit = False
        if any(u["open"] for u in p["units"]):
            if i > p["ei"] and o[i] <= p["stop"]:
                px, stop_hit = o[i], True
            elif l[i] <= p["stop"]:
                px, stop_hit = p["stop"], True
            if stop_hit:
                for u in p["units"]:
                    if u["open"]:
                        close_unit(u, px, True, i)
                ev(i, "STOP", f"손절선({p['stop']:.{spec['decimals']}f}) 도달 → 남은 물량 정리", px)
        if any(u["open"] for u in p["units"]) and i + 1 <= n:
            want = []
            uA = p["units"][0]
            if uA["open"] and s20[i] < 0:
                want.append("A")
                ev(i, "HALF" if half else "SELL_ALL",
                   "20일선 기울기 꺾임 → 다음 봉 시가 " + ("절반 매도" if half else "전부 매도"), c[i])
            if half and p["units"][1]["open"] and c[i] < ma200[i]:
                want.append("B")
                ev(i, "SELL_REST", "종가가 200일선 아래 → 다음 봉 시가 나머지 매도", c[i])
            if want:
                p["pending_exit"] = want
            else:
                # 매도 임박
                if uA["open"]:
                    if near_sell[i] and not was_near["SELL_NEAR"]:
                        ev(i, "SELL_NEAR", f"20일선 기울기({s20[i]:+.3f})가 0 바로 위에서 내려가는 중 → 0 아래로 꺾이면 " + ("절반 매도" if half else "전부 매도"), c[i])
                    was_near["SELL_NEAR"] = bool(near_sell[i])
                elif half and p["units"][1]["open"]:
                    if near_rest[i] and not was_near["REST_NEAR"]:
                        ev(i, "REST_NEAR", f"가격이 200일선({ma200[i]:.{spec['decimals']}f}) 바로 위까지 내려옴 → 종가가 아래로 마감하면 나머지 매도", c[i])
                    was_near["REST_NEAR"] = bool(near_rest[i])
        if not any(u["open"] for u in p["units"]):
            was_near.update(SELL_NEAR=False, REST_NEAR=False, BUY_NEAR=False)
            trades.append(dict(entry_ts=p["entry_ts"], entry=p["entry"],
                               r=float(np.mean([u["r"] for u in p["units"]])),
                               micro=float(np.mean([u["micro"] for u in p["units"]])) * (2 if half else 1),
                               exit_ts=max(u["exit_ts"] for u in p["units"])))
            pos = None
            # 정리한 그 봉에서 바로 새 매수 신호도 확인
            if buy[i]:
                pending_buy = i
                ev(i, "BUY", "20일선 기울기 상승 전환 (200일선 위·상승, RSI ≥ 50) → 다음 봉 시가 매수", c[i])
        i += 1

    last = n - 1
    state: dict[str, Any] = dict(status="없음")
    live_close = float(df["close"].iat[-1])
    if pending_buy is not None and pos is None:
        state = dict(status="매수 신호", note="다음 봉 시가 매수 예정", ref=round(c[pending_buy], spec["decimals"]),
                     pullback=round(c[pending_buy] - 0.25 * atr[pending_buy], spec["decimals"]),
                     stop=round(c[pending_buy] - max(atr[pending_buy] * 1.5, tick * 5), spec["decimals"]))
    elif pos is not None:
        open_units = [u for u in pos["units"] if u["open"]]
        qty = len(open_units)
        r_now = (live_close - pos["entry"]) / pos["risk"]
        state = dict(status=("보유 (2계약)" if qty == 2 else "절반 보유" if half else "보유"),
                     entry=round(pos["entry"], spec["decimals"]), entry_kst=d["time_kst"].iat[pos["ei"]],
                     stop=round(pos["stop"], spec["decimals"]), r_now=round(r_now, 2),
                     micro_now=round((live_close - pos["entry"]) / tick * mtv * qty, 1),
                     pending=pos.get("pending_exit"))
    state.update(s20=round(float(s20[last]), 3) if np.isfinite(s20[last]) else None,
                 above200=bool(c[last] > ma200[last]) if np.isfinite(ma200[last]) else None,
                 dist200_pct=round((c[last] / ma200[last] - 1) * 100, 2) if np.isfinite(ma200[last]) else None,
                 rsi=round(float(rsi[last]), 1) if np.isfinite(rsi[last]) else None,
                 signal_bar_kst=d["time_kst"].iat[last])
    return dict(events=events, trades=trades, state=state)


# ------------------------------------------------------------------ 사다리 전략 (금 전용, 12-02 연구)
LADDER_SYMBOLS = ("GC=F",)           # 사다리 전략 (준비+골든크로스 매수) — 금만
RECLAIM_SYMBOLS = ("NQ=F", "GC=F", "CL=F")   # 120선 회복 전략 — 3종목
SLOPE_ALERT_SYMBOLS = ("NQ=F", "CL=F")   # 기울기 전략 알림 — 금은 끔 (2026-12 점검: 금 기울기 최근 1년 손해, 금은 사다리·120선 회복만)
RECLAIM_BELOW, RECLAIM_HOLD = 10, 3   # 120선 아래 10봉 이상 → 돌파 후 3봉 연속 위 마감
LADDER_LINES = (30, 100, 250)
LADDER_STOP_ATR = 4.0


def run_ladder(df: pd.DataFrame, spec: dict, entry: str = "gc") -> dict[str, Any]:
    """준비 '주가>5선>40선>20선'(최근 50봉 안) + 20선↗40선 골든크로스 → 다음 봉 시가 매수.
    매도선 사다리 30→100→250선(정배열이 이어지는 가장 긴 선, 한 번 올라간 단계는 유지),
    종가 < 기준선이면 다음 봉 시가 매도. 비상 손절 4 ATR. (research_exit_ladder.py)"""
    d = df[df["complete"]].reset_index(drop=True)
    o, l, c = (d[k].to_numpy(float) for k in ("open", "low", "close"))
    atr = d["atr"].to_numpy(float)
    cs = d["close"]
    ma = {w: cs.rolling(w, min_periods=w).mean().to_numpy() for w in (5, 20, 40) + LADDER_LINES}
    ts = d["ts_utc"].to_numpy(np.int64)
    n = len(c)
    ok = np.isfinite(ma[40]) & np.isfinite(ma[LADDER_LINES[-1]]) & np.isfinite(atr)
    setup = ok & (c > ma[5]) & (ma[5] > ma[40]) & (ma[40] > ma[20])
    recent = pd.Series(setup).rolling(50, min_periods=1).max().shift(1).fillna(0).to_numpy().astype(bool)
    gc = ok & (np.r_[np.nan, ma[20][:-1]] <= np.r_[np.nan, ma[40][:-1]]) & (ma[20] > ma[40])
    gap = (ma[40] - ma[20]) / atr
    gap1 = np.r_[np.nan, gap[:-1]]
    if entry == "gc":
        P, LABEL = "L_", "사다리"
        buy = gc & recent
        near_buy = ok & recent & (ma[20] < ma[40]) & (gap <= 0.25) & (gap < gap1)
        buy_txt = "준비(주가>5>40>20) 뒤 20선이 40선 상향 돌파"
        near_txt = lambda i: f"준비 상태에서 20선이 40선 바로 아래까지 올라옴 (간격 {gap[i]:.2f} ATR) → 넘으면 매수 신호"  # noqa: E731
    else:
        # 120선 회복: 120선 아래 RECLAIM_BELOW봉 이상 → 위로 올라온 뒤 RECLAIM_HOLD봉 연속 위 마감
        P, LABEL = "R_", "120회복"
        m120 = cs.rolling(120, min_periods=120).mean().to_numpy()
        above = np.isfinite(m120) & (c > m120)
        below = np.isfinite(m120) & (c < m120)
        run_below = pd.Series(below.astype(int)).groupby((~below).cumsum()).cumsum().to_numpy()
        run_above = pd.Series(above.astype(int)).groupby((~above).cumsum()).cumsum().to_numpy()
        # 위로 올라오기 직전의 아래 구간 길이
        prev_below = np.zeros(n, int)
        for t in range(1, n):
            prev_below[t] = run_below[t - 1] if above[t] and not above[t - 1] else (prev_below[t - 1] if above[t] else 0)
        qualified = above & (prev_below >= RECLAIM_BELOW)
        buy = ok & qualified & (run_above == RECLAIM_HOLD)
        near_buy = ok & qualified & (run_above >= 1) & (run_above < RECLAIM_HOLD)
        buy_txt = f"120선 아래 {RECLAIM_BELOW}봉 이상 있다가 올라와 {RECLAIM_HOLD}봉 버팀"
        near_txt = lambda i: f"120선({m120[i]:,.{spec['decimals']}f}) 회복 중 ({int(run_above[i])}/{RECLAIM_HOLD}봉 버팀) → {RECLAIM_HOLD}봉 버티면 매수 신호"  # noqa: E731
    lines = [ma[w] for w in LADDER_LINES]
    tick, tv, mtv = spec["tick"], spec["tick_value"], spec["micro_tick_value"]
    dec = spec["decimals"]
    events: list[dict] = []
    trades: list[dict] = []

    def ev(i, kind, text, price):
        kind = P + kind
        e = dict(ts=int(ts[i]), bar_kst=d["time_kst"].iat[i], kind=kind, text=text, price=round(float(price), dec), strategy=LABEL)
        if kind.endswith("_BUY") and np.isfinite(atr[i]):
            e["atr"] = float(atr[i])
        events.append(e)

    pos = None
    pending_buy = None
    pending_sell = None
    was_near_buy = was_near_sell = False
    i = 260
    while i < n:
        if pos is None:
            if pending_buy is not None:
                si = pending_buy
                pending_buy = None
                a = atr[si]
                pos = dict(entry=o[i], ei=i, entry_ts=int(ts[i]), stop=o[i] - LADDER_STOP_ATR * a, risk=max(1.5 * a, tick * 5), stage=0)
                was_near_sell = False
            else:
                if buy[i]:
                    pending_buy = i
                    ev(i, "BUY", f"{buy_txt} → 다음 봉 시가 매수 (비상 손절 {c[i] - LADDER_STOP_ATR * atr[i]:,.{dec}f})", c[i])
                    was_near_buy = False
                else:
                    if near_buy[i] and not was_near_buy:
                        ev(i, "BUY_NEAR", near_txt(i), c[i])
                    was_near_buy = bool(near_buy[i])
                i += 1
                continue
        p = pos
        if pending_sell is not None:
            px, why = o[i], pending_sell
            pending_sell = None
            p["exit"], p["why"], p["xi"] = px, why, i
        elif (i > p["ei"] and o[i] <= p["stop"]) or l[i] <= p["stop"]:
            px = o[i] if (i > p["ei"] and o[i] <= p["stop"]) else p["stop"]
            p["exit"], p["why"], p["xi"] = px, "비상 손절", i
            ev(i, "STOP", f"비상 손절선({p['stop']:,.{dec}f}) 도달 → 정리", px)
        else:
            st = 0
            while st + 1 < len(lines) and lines[st][i] >= lines[st + 1][i]:
                st += 1
            p["stage"] = max(p["stage"], st)
            line = lines[p["stage"]][i]
            if c[i] < line:
                pending_sell = f"{LADDER_LINES[p['stage']]}선 이탈"
                ev(i, "SELL", f"종가가 매도 기준선({LADDER_LINES[p['stage']]}선 {line:,.{dec}f}) 아래 → 다음 봉 시가 매도", c[i])
            else:
                near = (c[i] - line) / atr[i] <= 0.3 and c[i] < c[i - 1]
                if near and not was_near_sell:
                    ev(i, "SELL_NEAR", f"가격이 매도 기준선({LADDER_LINES[p['stage']]}선 {line:,.{dec}f}) 바로 위까지 내려옴 → 아래로 마감하면 매도", c[i])
                was_near_sell = bool(near)
        if "exit" in p:
            raw_ticks = (p["exit"] - p["entry"]) / tick - 2 - (1 if p["why"] == "비상 손절" else 0)
            trades.append(dict(entry_ts=p["entry_ts"], exit_ts=int(ts[p["xi"]]), entry=p["entry"],
                               r=(raw_ticks * tv - spec["comm_std"]) / (p["risk"] / tick * tv),
                               micro=raw_ticks * mtv - spec["comm_micro"], why=p["why"]))
            pos = None
            if buy[i]:
                pending_buy = i
                ev(i, "BUY", f"{buy_txt} → 다음 봉 시가 매수", c[i])
        i += 1
    last = n - 1
    if pos is not None:
        st_line = lines[pos["stage"]][last]
        state = dict(status="보유", entry=round(pos["entry"], dec), entry_kst=d["time_kst"].iat[pos["ei"]], stop=round(pos["stop"], dec),
                     stage=f"{LADDER_LINES[pos['stage']]}선 ({pos['stage'] + 1}단계)", line=round(float(st_line), dec),
                     r_now=round((float(df["close"].iat[-1]) - pos["entry"]) / pos["risk"], 2),
                     micro_now=round((float(df["close"].iat[-1]) - pos["entry"]) / tick * mtv, 1), pending=pending_sell)
    elif pending_buy is not None:
        state = dict(status="매수 신호", note="다음 봉 시가 매수 예정", ref=round(c[pending_buy], dec))
    else:
        state = dict(status="없음", setup_recent=bool(recent[last]), gap_atr=round(float(gap[last]), 2) if np.isfinite(gap[last]) else None)
    return dict(events=events, trades=trades, state=state)


# ------------------------------------------------------------------ 숏 전략 (시험용, 12-14 연구: research_short_grid / _6y / _max)
# 크루드: 일봉 '200일선 하락 중 200일선 하향 돌파' 숏, 50일선 위 마감이면 되사기 (25년 40회 평균 +0.71R — 이익은 2014·2020 폭락에 몰림 = 하락장 보험)
# 금: 1시간봉 '200선 아래·하락 중 20선↘40선 데드크로스' 숏, 20선 위 마감이면 되사기 (최근 2년 52회 +0.62R, 일봉 25년에선 안 통함 → 시험용)
SHORT_MODE = {"CL=F": "daily", "GC=F": "hourly"}
SHORT_STOP_ATR = 1.5
SHORT_RULE = {"daily": "일봉: 200일선이 내려가는 중 종가가 200일선 아래로 → 다음 봉 시가 숏 · 종가가 50일선 위면 되사기 · 손절 1.5 ATR (하락장 보험용)",
              "hourly": "1시간봉: 200선 아래·하락 중 20선↘40선 데드크로스 → 다음 봉 시가 숏 · 종가가 20선 위면 되사기 · 손절 1.5 ATR (시험용)"}


def run_short(df: pd.DataFrame, spec: dict, mode: str) -> dict[str, Any]:
    d = df[df["complete"]].reset_index(drop=True)
    o, h, c = (d[k].to_numpy(float) for k in ("open", "high", "close"))
    atr = d["atr"].to_numpy(float)
    cs = d["close"]
    ma = {w: cs.rolling(w, min_periods=w).mean().to_numpy() for w in (20, 40, 50, 200)}
    ts = d["ts_utc"].to_numpy(np.int64)
    n = len(c)
    m200, m200_10 = ma[200], np.r_[np.full(10, np.nan), ma[200][:-10]]
    cp = np.r_[np.nan, c[:-1]]
    ok = np.isfinite(m200_10) & np.isfinite(atr)
    falling = ok & (m200 < m200_10)
    if mode == "daily":
        bar_txt = (pd.to_datetime(d["ts_utc"], unit="s", utc=True).dt.tz_convert("America/New_York").dt.strftime("%m-%d") + " 일봉").tolist()
        exit_line, exit_name = ma[50], "50일선"
        short = falling & (cp >= np.r_[np.nan, m200[:-1]]) & (c < m200)
        near = falling & (c >= m200) & ((c - m200) / atr <= 0.3) & (c < cp)
        short_txt = "200일선이 내려가는 중 종가가 200일선 아래로 마감"
        near_txt = lambda i: f"200일선({m200[i]:,.{spec['decimals']}f}) 바로 위까지 내려옴 → 아래로 마감하면 숏 신호"  # noqa: E731
    else:
        bar_txt = d["time_kst"].tolist()
        exit_line, exit_name = ma[20], "20선"
        gap = (ma[20] - ma[40]) / atr
        gap1 = np.r_[np.nan, gap[:-1]]
        down = falling & (c < m200)
        short = down & (np.r_[np.nan, ma[20][:-1]] >= np.r_[np.nan, ma[40][:-1]]) & (ma[20] < ma[40])
        near = down & (ma[20] >= ma[40]) & (gap <= 0.25) & (gap < gap1)
        short_txt = "200선 아래·하락 중 20선이 40선 아래로 (데드크로스)"
        near_txt = lambda i: f"200선 아래·하락 중 20선이 40선 바로 위까지 내려옴 (간격 {gap[i]:.2f} ATR) → 뚫으면 숏 신호"  # noqa: E731
    tick, tv, mtv, dec = spec["tick"], spec["tick_value"], spec["micro_tick_value"], spec["decimals"]
    events: list[dict] = []
    trades: list[dict] = []

    def ev(i, kind, text, price):
        e = dict(ts=int(ts[i]), bar_kst=bar_txt[i], kind="S_" + kind, text=text, price=round(float(price), dec), strategy="숏",
                 daily=(mode == "daily"))
        if kind == "SHORT":
            e["atr"] = float(atr[i])
        events.append(e)

    pos, pending_short, pending_cover = None, None, False
    was_near = was_near_cover = False
    for i in range(210, n):
        if pos is None:
            if pending_short is not None:
                a = atr[pending_short]
                pos = dict(entry=o[i], ei=i, entry_ts=int(ts[i]), stop=o[i] + SHORT_STOP_ATR * a, risk=max(SHORT_STOP_ATR * a, tick * 5))
                pending_short = None
                was_near_cover = False
            else:
                if short[i]:
                    pending_short = i
                    ev(i, "SHORT", f"{short_txt} → 다음 봉 시가 숏(매도 진입) · 손절 {c[i] + SHORT_STOP_ATR * atr[i]:,.{dec}f}", c[i])
                    was_near = False
                else:
                    if near[i] and not was_near:
                        ev(i, "SHORT_NEAR", near_txt(i), c[i])
                    was_near = bool(near[i])
                continue
        p = pos
        if pending_cover:
            p["exit"], p["why"], p["xi"] = o[i], "되사기", i
            pending_cover = False
        elif (i > p["ei"] and o[i] >= p["stop"]) or h[i] >= p["stop"]:
            px = o[i] if (i > p["ei"] and o[i] >= p["stop"]) else p["stop"]
            p["exit"], p["why"], p["xi"] = px, "손절", i
            ev(i, "STOP", f"숏 손절선({p['stop']:,.{dec}f}) 도달 → 되사서 정리", px)
        elif c[i] > exit_line[i]:
            pending_cover = True
            ev(i, "COVER", f"종가가 {exit_name}({exit_line[i]:,.{dec}f}) 위 → 다음 봉 시가 되사기(숏 청산)", c[i])
        else:
            nc = (exit_line[i] - c[i]) / atr[i] <= 0.3 and c[i] > cp[i]
            if nc and not was_near_cover:
                ev(i, "COVER_NEAR", f"가격이 {exit_name}({exit_line[i]:,.{dec}f}) 바로 아래까지 올라옴 → 위로 마감하면 되사기", c[i])
            was_near_cover = bool(nc)
        if "exit" in p:
            raw_ticks = (p["entry"] - p["exit"]) / tick - 2 - (1 if p["why"] == "손절" else 0)
            trades.append(dict(entry_ts=p["entry_ts"], exit_ts=int(ts[p["xi"]]), entry=p["entry"],
                               r=(raw_ticks * tv - spec["comm_std"]) / (p["risk"] / tick * tv), micro=raw_ticks * mtv - spec["comm_micro"], why=p["why"]))
            pos = None
    last = n - 1
    if pos is not None:
        px = float(df["close"].iat[-1])
        state = dict(status="숏 보유", entry=round(pos["entry"], dec), entry_kst=bar_txt[pos["ei"]], stop=round(pos["stop"], dec),
                     line=round(float(exit_line[last]), dec), line_name=exit_name,
                     r_now=round((pos["entry"] - px) / pos["risk"], 2), micro_now=round((pos["entry"] - px) / tick * mtv, 1), pending=pending_cover)
    elif pending_short is not None:
        state = dict(status="숏 신호", note="다음 봉 시가 숏 예정", ref=round(c[pending_short], dec))
    else:
        state = dict(status="없음", down=bool(falling[last] and c[last] < m200[last]) if np.isfinite(m200[last]) else None,
                     dist200_pct=round((c[last] / m200[last] - 1) * 100, 2) if np.isfinite(m200[last]) else None)
    return dict(events=events, trades=trades, state=state)


# ------------------------------------------------------------------ 일봉 돌파 전략 (12-15 연구: research_periods_daily · research_tl_combo)
# 종가가 직전 20일 최고가 위로 → 다음 날 시가 2계약 매수
# 매도 반반: 절반(A)은 종가 < 50일선, 나머지(B)는 종가 < 180일 하단 추세선(저가 바깥 접선) → 다음 날 시가 · 손절 1.5 ATR(남은 계약 전부)
# 일봉 25년 3종목: 반반 +225.9R (50일선만 +198.8R), 최대 손실 같음, 2023~2026 해마다 플러스
BREAKOUT_SYMBOLS = ("NQ=F", "GC=F")
BREAKOUT_N, BREAKOUT_EXIT, BREAKOUT_STOP_ATR, BREAKOUT_TL = 20, 50, 1.5, 180
BREAKOUT_RULE = ("일봉: 종가가 직전 20일 최고가 위로 → 다음 날 시가 2계약 매수 · 절반은 종가 < 50일선, "
                 "나머지는 종가 < 180일 하단 추세선에서 매도 · 손절 1.5 ATR (1년 4~5번)")
BIGTREND_SYMBOLS = ("NQ=F", "GC=F")
BIGTREND_RULE = "참고 알림: 종가가 180일 상단 추세선 위로 돌파 + 200일선 위·상승 → 큰 추세 시작 가능 · 180일 하단 추세선 아래로 마감하면 끝 (1년 2~3번)"


def daily_trendlines(d: pd.DataFrame, w: int = BREAKOUT_TL) -> tuple[np.ndarray, np.ndarray]:
    """일봉 w일 상단(고가)·하단(저가) 바깥 접선의 각 봉 값 (그 봉 제외 → 미래 정보 없음)."""
    hi, lo = d["high"].to_numpy(float), d["low"].to_numpy(float)
    n = len(hi)
    up, dn = np.full(n, np.nan), np.full(n, np.nan)
    for t in range(w + 10, n):
        r = fit_line(hi, t, w, "upper")
        if r:
            up[t] = r[3]
        r = fit_line(lo, t, w, "lower")
        if r:
            dn[t] = r[3]
    return up, dn


def run_breakout(df: pd.DataFrame, spec: dict) -> dict[str, Any]:
    d = df[df["complete"]].reset_index(drop=True)
    o, l, c, hi = (d[k].to_numpy(float) for k in ("open", "low", "close", "high"))
    atr = d["atr"].to_numpy(float)
    ma50 = d["close"].rolling(BREAKOUT_EXIT, min_periods=BREAKOUT_EXIT).mean().to_numpy()
    hh = pd.Series(hi).rolling(BREAKOUT_N, min_periods=BREAKOUT_N).max().shift(1).to_numpy()
    _, tl_dn = daily_trendlines(d)
    ts = d["ts_utc"].to_numpy(np.int64)
    bar_txt = (pd.to_datetime(d["ts_utc"], unit="s", utc=True).dt.tz_convert("America/New_York").dt.strftime("%m-%d") + " 일봉").tolist()
    n = len(c)
    cp, hhp = np.r_[np.nan, c[:-1]], np.r_[np.nan, hh[:-1]]
    ok = np.isfinite(hh) & np.isfinite(atr) & np.isfinite(ma50)
    buy = ok & (c > hh) & (cp <= hhp)
    near = ok & (c <= hh) & ((hh - c) / atr <= 0.3) & (c > cp)
    tick, tv, mtv, dec = spec["tick"], spec["tick_value"], spec["micro_tick_value"], spec["decimals"]
    events: list[dict] = []
    trades: list[dict] = []

    def ev(i, kind, text, price):
        e = dict(ts=int(ts[i]), bar_kst=bar_txt[i], kind="B_" + kind, text=text, price=round(float(price), dec), strategy="돌파", daily=True)
        if kind == "BUY":
            e["atr"] = float(atr[i])
        events.append(e)

    def close_units(p, units, px, why, i):
        for u in units:
            ent = p.get("uent", {}).get(u, p["entry"])
            raw_ticks = (px - ent) / tick - 2 - (1 if why == "손절" else 0)
            trades.append(dict(entry_ts=p["entry_ts"], exit_ts=int(ts[i]), entry=p["entry"], unit=u,
                               r=(raw_ticks * tv - spec["comm_std"]) / (p["risk"] / tick * tv), micro=raw_ticks * mtv - spec["comm_micro"], why=why))
        p["units"] = [u for u in p["units"] if u not in units]

    pos, pending_buy = None, None
    pend: list[str] = []          # 다음 날 시가에 팔 계약
    was_near = False
    near_flags = {"A": False, "B": False}
    for i in range(60, n):
        if pos is None:
            if pending_buy is not None:
                a = atr[pending_buy]
                pos = dict(entry=o[i], ei=i, entry_ts=int(ts[i]), stop=o[i] - BREAKOUT_STOP_ATR * a, risk=max(BREAKOUT_STOP_ATR * a, tick * 5), units=["A", "B"],
                           uent={}, added=False, pend_add=False)
                pending_buy = None
                near_flags = {"A": False, "B": False}
            else:
                if buy[i]:
                    pending_buy = i
                    ev(i, "BUY", f"종가가 직전 {BREAKOUT_N}일 최고가({hh[i]:,.{dec}f}) 위로 돌파 → 다음 날 시가 2계약 매수 · 손절 {c[i] - BREAKOUT_STOP_ATR * atr[i]:,.{dec}f}", c[i])
                    was_near = False
                else:
                    if near[i] and not was_near:
                        ev(i, "BUY_NEAR", f"직전 {BREAKOUT_N}일 최고가({hh[i]:,.{dec}f}) 바로 아래까지 올라옴 → 위로 마감하면 매수 신호", c[i])
                    was_near = bool(near[i])
                continue
        p = pos
        if pend:
            close_units(p, pend, o[i], "매도", i)
            pend = []
        if p.get("pend_add") and "A" in p["units"]:
            p["units"].append("C")          # 피라미딩: +1R 넘으면 1계약 추가 (50일선 몫과 함께 매도)
            p["uent"]["C"] = o[i]
        p["pend_add"] = False
        if p["units"] and ((i > p["ei"] and o[i] <= p["stop"]) or l[i] <= p["stop"]):
            px = o[i] if (i > p["ei"] and o[i] <= p["stop"]) else p["stop"]
            ev(i, "STOP", f"손절선({p['stop']:,.{dec}f}) 도달 → 남은 {len(p['units'])}계약 정리", px)
            close_units(p, list(p["units"]), px, "손절", i)
        elif p["units"]:
            sell_a = "A" in p["units"] and c[i] < ma50[i]
            sell_b = "B" in p["units"] and i > p["ei"] and np.isfinite(tl_dn[i]) and c[i] < tl_dn[i]
            cpart = ["C"] if "C" in p["units"] else []
            if sell_a and sell_b:
                pend = ["A", "B"] + cpart
                ev(i, "SELL", f"종가가 50일선({ma50[i]:,.{dec}f})과 180일 추세선({tl_dn[i]:,.{dec}f}) 모두 아래 → 다음 날 시가 전부 매도", c[i])
            elif sell_a:
                pend = ["A"] + cpart
                ev(i, "HALF", f"종가가 50일선({ma50[i]:,.{dec}f}) 아래 → 다음 날 시가 절반 매도 (나머지는 180일 추세선까지 보유)", c[i])
            elif sell_b:
                pend = ["B"]
                ev(i, "SELL_REST" if "A" not in p["units"] else "HALF_TL",
                   f"종가가 180일 하단 추세선({tl_dn[i]:,.{dec}f}) 아래 → 다음 날 시가 " + ("나머지 매도" if "A" not in p["units"] else "추세선 몫 절반 매도"), c[i])
            else:
                if not p["added"] and "A" in p["units"] and c[i] >= p["entry"] + p["risk"] and i + 1 < n:
                    p["added"], p["pend_add"] = True, True
                    ev(i, "ADD", f"매수가 {p['entry']:,.{dec}f}보다 1R({p['risk']:,.{dec}f}) 넘게 오름 → 다음 날 시가 1계약 추가 매수 (피라미딩 · 50일선 몫과 함께 매도 · 손절 그대로)", c[i])
                for u, line, nm in (("A", ma50[i], "50일선"), ("B", tl_dn[i], "180일 추세선")):
                    if u not in p["units"] or not np.isfinite(line):
                        continue
                    nr = (c[i] - line) / atr[i] <= 0.3 and c[i] < cp[i]
                    if nr and not near_flags[u]:
                        ev(i, "SELL_NEAR" if u == "A" else "REST_NEAR", f"가격이 {nm}({line:,.{dec}f}) 바로 위까지 내려옴 → 아래로 마감하면 " + ("절반" if u == "A" else "추세선 몫") + " 매도", c[i])
                    near_flags[u] = bool(nr)
        if not p["units"] and not pend:
            pos = None
    last = n - 1
    if pos is not None:
        px = float(df["close"].iat[-1])
        k = len(pos["units"])
        parts = []
        if "A" in pos["units"]:
            parts.append(f"절반 50일선 {ma50[last]:,.{dec}f}")
        if "B" in pos["units"] and np.isfinite(tl_dn[last]):
            parts.append(f"나머지 180일 추세선 {tl_dn[last]:,.{dec}f}")
        state = dict(status="보유", entry=round(pos["entry"], dec), entry_kst=bar_txt[pos["ei"]], stop=round(pos["stop"], dec), units=k,
                     next_add=None if pos["added"] else round(pos["entry"] + pos["risk"], dec),
                     stage=" · ".join(parts), line=round(float(max(ma50[last] if "A" in pos["units"] else -np.inf,
                                                                  tl_dn[last] if "B" in pos["units"] and np.isfinite(tl_dn[last]) else -np.inf)), dec),
                     r_now=round((px - pos["entry"]) / pos["risk"], 2),
                     micro_now=round(sum(px - pos["uent"].get(u, pos["entry"]) for u in pos["units"]) / tick * mtv, 1), pending=pend)
    elif pending_buy is not None:
        state = dict(status="매수 신호", note="다음 날 시가 매수 예정", ref=round(c[pending_buy], dec))
    else:
        state = dict(status="없음", high20=round(float(hh[last]), dec) if np.isfinite(hh[last]) else None,
                     dist_pct=round((c[last] / hh[last] - 1) * 100, 2) if np.isfinite(hh[last]) else None)
    return dict(events=events, trades=trades, state=state)


# ------------------------------------------------------------------ 초기 반전 전략 (12-16 추세선×이동평균 조합 프로젝트: research_tlma_*)
# 종가가 20일선 위로 돌파 & 180일 상방 추세선(고가 접선)이 아직 내려오는 중 & 종가 > 40일선 → 다음 날 시가 매수
# 종가 < 180일 하방 추세선(저가 접선) → 다음 날 시가 매도 · 손절 4 ATR
# 일봉 25년: 금 50회 1회 +3.05R(학습·검증·시험 모두 +), 나스닥 47회 +1.39R(모두 +) · 1년 약 2번씩
REVERSAL_SYMBOLS = ("NQ=F", "GC=F")
REVERSAL_STOP_ATR = 4.0
REVERSAL_RULE = "일봉: 종가가 20일선 위로 돌파 + 180일 상방 추세선이 아직 내려오는 중 + 40일선 위 → 다음 날 시가 매수 · 종가 < 180일 하방 추세선이면 매도 · 손절 4 ATR (1년 약 2번)"


def run_reversal(df: pd.DataFrame, spec: dict) -> dict[str, Any]:
    d = df[df["complete"]].reset_index(drop=True)
    o, l, c, hi = (d[k].to_numpy(float) for k in ("open", "low", "close", "high"))
    atr = d["atr"].to_numpy(float)
    ma20 = d["close"].rolling(20, min_periods=20).mean().to_numpy()
    ma40 = d["close"].rolling(40, min_periods=40).mean().to_numpy()
    n = len(c)
    up_s, dn = np.full(n, np.nan), np.full(n, np.nan)
    for t in range(BREAKOUT_TL + 10, n):
        r = fit_line(hi, t, BREAKOUT_TL, "upper")
        if r:
            up_s[t] = r[2]
        r = fit_line(l, t, BREAKOUT_TL, "lower")
        if r:
            dn[t] = r[3]
    ts = d["ts_utc"].to_numpy(np.int64)
    bar_txt = (pd.to_datetime(d["ts_utc"], unit="s", utc=True).dt.tz_convert("America/New_York").dt.strftime("%m-%d") + " 일봉").tolist()
    cp, m20p = np.r_[np.nan, c[:-1]], np.r_[np.nan, ma20[:-1]]
    with np.errstate(invalid="ignore"):
        setup = (up_s < 0) & (c > ma40) & np.isfinite(atr)
        buy = setup & (c > ma20) & (cp <= m20p)
        near = setup & (c <= ma20) & ((ma20 - c) / atr <= 0.3) & (c > cp)
    tick, tv, mtv, dec = spec["tick"], spec["tick_value"], spec["micro_tick_value"], spec["decimals"]
    events: list[dict] = []
    trades: list[dict] = []

    def ev(i, kind, text, price):
        e = dict(ts=int(ts[i]), bar_kst=bar_txt[i], kind="V_" + kind, text=text, price=round(float(price), dec), strategy="반전", daily=True)
        if kind == "BUY":
            e["atr"] = float(atr[i])
        events.append(e)

    pos, pending_buy, pending_sell = None, None, False
    was_near = was_near_sell = False
    for i in range(BREAKOUT_TL + 10, n):
        if pos is None:
            if pending_buy is not None:
                a = atr[pending_buy]
                pos = dict(entry=o[i], ei=i, entry_ts=int(ts[i]), stop=o[i] - REVERSAL_STOP_ATR * a, risk=max(1.5 * a, tick * 5),
                           uents=[o[i]], adds=[1.0, 2.0], pend_add=False)
                pending_buy = None
                was_near_sell = False
            elif buy[i]:
                pending_buy = i
                ev(i, "BUY", f"종가가 20일선({ma20[i]:,.{dec}f}) 위로 돌파 · 180일 상방 추세선 아직 하락 중 · 40일선 위 → 다음 날 시가 매수 "
                             f"(비상 손절 {c[i] - REVERSAL_STOP_ATR * atr[i]:,.{dec}f})", c[i])
                was_near = False
                continue
            else:
                if near[i] and not was_near:
                    ev(i, "BUY_NEAR", f"20일선({ma20[i]:,.{dec}f}) 바로 아래까지 올라옴 (180일 상방 추세선 하락 중 · 40일선 위) → 위로 마감하면 매수 신호", c[i])
                was_near = bool(near[i])
                continue
        p = pos
        if p.get("pend_add"):
            p["uents"].append(o[i])          # 피라미딩 추가 체결 · 첫 추가 뒤 손절을 본전(첫 매수가)으로
            p["stop"] = max(p["stop"], p["entry"])
            p["pend_add"] = False
        if pending_sell:
            p["exit"], p["why"], p["xi"] = o[i], "매도", i
            pending_sell = False
        elif (i > p["ei"] and o[i] <= p["stop"]) or l[i] <= p["stop"]:
            px = o[i] if (i > p["ei"] and o[i] <= p["stop"]) else p["stop"]
            p["exit"], p["why"], p["xi"] = px, "손절", i
            ev(i, "STOP", f"{'본전 ' if p['stop'] >= p['entry'] else '비상 '}손절선({p['stop']:,.{dec}f}) 도달 → {len(p['uents'])}계약 정리", px)
        elif np.isfinite(dn[i]) and c[i] < dn[i]:
            pending_sell = True
            ev(i, "SELL", f"종가가 180일 하방 추세선({dn[i]:,.{dec}f}) 아래 → 다음 날 시가 매도", c[i])
        elif np.isfinite(dn[i]):
            if p["adds"] and c[i] >= p["entry"] + p["adds"][0] * p["risk"] and i + 1 < n:
                k_ = p["adds"].pop(0)
                p["pend_add"] = True
                ev(i, "ADD", f"매수가 {p['entry']:,.{dec}f}보다 {k_:g}R 넘게 오름 → 다음 날 시가 1계약 추가 매수 (피라미딩 · 손절을 본전 {p['entry']:,.{dec}f}으로 올림)", c[i])
            ns = (c[i] - dn[i]) / atr[i] <= 0.3 and c[i] < cp[i]
            if ns and not was_near_sell:
                ev(i, "SELL_NEAR", f"가격이 180일 하방 추세선({dn[i]:,.{dec}f}) 바로 위까지 내려옴 → 아래로 마감하면 매도 ({len(p['uents'])}계약)", c[i])
            was_near_sell = bool(ns)
        if "exit" in p:
            for ue in p["uents"]:
                raw_ticks = (p["exit"] - ue) / tick - 2 - (1 if p["why"] == "손절" else 0)
                trades.append(dict(entry_ts=p["entry_ts"], exit_ts=int(ts[p["xi"]]), entry=ue,
                                   r=(raw_ticks * tv - spec["comm_std"]) / (p["risk"] / tick * tv), micro=raw_ticks * mtv - spec["comm_micro"], why=p["why"]))
            pos = None
    last = n - 1
    if pos is not None:
        px = float(df["close"].iat[-1])
        state = dict(status="보유", entry=round(pos["entry"], dec), entry_kst=bar_txt[pos["ei"]], stop=round(pos["stop"], dec), units=len(pos["uents"]),
                     stage="180일 하방 추세선", line=round(float(dn[last]), dec) if np.isfinite(dn[last]) else None,
                     next_add=round(pos["entry"] + pos["adds"][0] * pos["risk"], dec) if pos["adds"] else None,
                     r_now=round((px - pos["entry"]) / pos["risk"], 2), micro_now=round(sum(px - ue for ue in pos["uents"]) / tick * mtv, 1), pending=pending_sell)
    elif pending_buy is not None:
        state = dict(status="매수 신호", note="다음 날 시가 매수 예정", ref=round(c[pending_buy], dec))
    else:
        state = dict(status="없음", up_falling=bool(up_s[last] < 0) if np.isfinite(up_s[last]) else None,
                     above40=bool(c[last] > ma40[last]) if np.isfinite(ma40[last]) else None,
                     ma20=round(float(ma20[last]), dec) if np.isfinite(ma20[last]) else None,
                     dist20_pct=round((c[last] / ma20[last] - 1) * 100, 2) if np.isfinite(ma20[last]) else None)
    return dict(events=events, trades=trades, state=state)


# ------------------------------------------------------------------ 눌림 반등 전략 (12-16 연구: research_new_ideas) — 나스닥만
# 종가 > 200일선 & 2일 RSI < 10 → 다음 날 시가 매수 · 종가 > 5일선(또는 10일째) → 다음 날 시가 매도 · 비상 손절 3 ATR
# 일봉 25년 나스닥: 216회 승률 71% 1회 +0.20R, 세 시대 모두 +14R 안팎 · 일봉 돌파와 월별 상관 -0.01 → 함께 운용 시 손익÷최대손실 6.2 → 19.4
DIP_SYMBOLS = ("NQ=F",)
DIP_STOP_ATR, DIP_MAX_HOLD = 3.0, 10
DIP_RULE = "일봉: 200일선 위에서 2일 RSI < 10 (급한 눌림) → 다음 날 시가 매수 · 종가가 5일선 위면 매도(이익 실현) · 10일째엔 그냥 매도 · 비상 손절 3 ATR (1년 8~9번, 며칠짜리)"


def run_dip(df: pd.DataFrame, spec: dict) -> dict[str, Any]:
    d = df[df["complete"]].reset_index(drop=True)
    o, l, c = (d[k].to_numpy(float) for k in ("open", "low", "close"))
    atr = d["atr"].to_numpy(float)
    cs = d["close"]
    dd = cs.diff()
    g = dd.clip(lower=0).ewm(alpha=1 / 2, adjust=False, min_periods=2).mean()
    ls = (-dd).clip(lower=0).ewm(alpha=1 / 2, adjust=False, min_periods=2).mean()
    rsi2 = (100 - 100 / (1 + g / ls.replace(0, np.nan))).fillna(100).to_numpy()
    ma200, ma5 = cs.rolling(200, min_periods=200).mean().to_numpy(), cs.rolling(5, min_periods=5).mean().to_numpy()
    ts = d["ts_utc"].to_numpy(np.int64)
    bar_txt = (pd.to_datetime(d["ts_utc"], unit="s", utc=True).dt.tz_convert("America/New_York").dt.strftime("%m-%d") + " 일봉").tolist()
    n = len(c)
    cp = np.r_[np.nan, c[:-1]]
    with np.errstate(invalid="ignore"):
        up = np.nan_to_num(c > ma200).astype(bool) & np.isfinite(atr)
        buy = up & (rsi2 < 10)
        near = up & (rsi2 >= 10) & (rsi2 < 25) & (c < cp)
    tick, tv, mtv, dec = spec["tick"], spec["tick_value"], spec["micro_tick_value"], spec["decimals"]
    events: list[dict] = []
    trades: list[dict] = []

    def ev(i, kind, text, price):
        e = dict(ts=int(ts[i]), bar_kst=bar_txt[i], kind="P_" + kind, text=text, price=round(float(price), dec), strategy="반등", daily=True)
        if kind == "BUY":
            e["atr"] = float(atr[i])
        events.append(e)

    pos, pending_buy, pending_sell, was_near = None, None, None, False
    for i in range(210, n):
        if pos is None:
            if pending_buy is not None:
                a = atr[pending_buy]
                pos = dict(entry=o[i], ei=i, entry_ts=int(ts[i]), stop=o[i] - DIP_STOP_ATR * a, risk=max(1.5 * a, tick * 5))
                pending_buy = None
            elif buy[i]:
                pending_buy = i
                ev(i, "BUY", f"200일선 위에서 2일 RSI {rsi2[i]:.0f} (10 아래 급한 눌림) → 다음 날 시가 매수 · 종가가 5일선 위로 오면 매도 "
                             f"(비상 손절 {c[i] - DIP_STOP_ATR * atr[i]:,.{dec}f})", c[i])
                was_near = False
                continue
            else:
                if near[i] and not was_near:
                    ev(i, "BUY_NEAR", f"200일선 위에서 2일 RSI {rsi2[i]:.0f}까지 내려옴 → 10 아래로 마감하면 매수 신호", c[i])
                was_near = bool(near[i])
                continue
        p = pos
        if pending_sell:
            p["exit"], p["why"], p["xi"] = o[i], pending_sell, i
            pending_sell = None
        elif (i > p["ei"] and o[i] <= p["stop"]) or l[i] <= p["stop"]:
            px = o[i] if (i > p["ei"] and o[i] <= p["stop"]) else p["stop"]
            p["exit"], p["why"], p["xi"] = px, "손절", i
            ev(i, "STOP", f"비상 손절선({p['stop']:,.{dec}f}) 도달 → 정리", px)
        elif c[i] > ma5[i]:
            pending_sell = "5일선 회복"
            ev(i, "SELL", f"종가가 5일선({ma5[i]:,.{dec}f}) 위로 회복 → 다음 날 시가 매도 (이익 실현)", c[i])
        elif i - p["ei"] + 1 >= DIP_MAX_HOLD:
            pending_sell = "10일 경과"
            ev(i, "SELL", f"{DIP_MAX_HOLD}일째 5일선을 못 넘음 → 다음 날 시가 매도 (기간 만료)", c[i])
        if "exit" in p:
            raw_ticks = (p["exit"] - p["entry"]) / tick - 2 - (1 if p["why"] == "손절" else 0)
            trades.append(dict(entry_ts=p["entry_ts"], exit_ts=int(ts[p["xi"]]), entry=p["entry"],
                               r=(raw_ticks * tv - spec["comm_std"]) / (p["risk"] / tick * tv), micro=raw_ticks * mtv - spec["comm_micro"], why=p["why"]))
            pos = None
    last = n - 1
    if pos is not None:
        px = float(df["close"].iat[-1])
        state = dict(status="보유", entry=round(pos["entry"], dec), entry_kst=bar_txt[pos["ei"]], stop=round(pos["stop"], dec),
                     stage="5일선 (위로 마감하면 이익 실현)", line=round(float(ma5[last]), dec), take_profit=True,
                     days_left=max(0, DIP_MAX_HOLD - (last - pos["ei"] + 1)),
                     r_now=round((px - pos["entry"]) / pos["risk"], 2), micro_now=round((px - pos["entry"]) / tick * mtv, 1), pending=pending_sell)
    elif pending_buy is not None:
        state = dict(status="매수 신호", note="다음 날 시가 매수 예정", ref=round(c[pending_buy], dec))
    else:
        state = dict(status="없음", rsi2=round(float(rsi2[last]), 1), above200=bool(up[last]))
    return dict(events=events, trades=trades, state=state)


# ------------------------------------------------------------------ 큰 흐름 (12-16 연구: research_regime_ls · research_regime_short_fast · research_tl_short_daily)
# 일봉 50일선 > 200일선 → 상승(롱) · 아니면 하락(쉬기). 25년: 상승일 때만 롱이면 나스닥 최대 낙폭 -71% → -28%.
# 하락 흐름에서 숏은 200·120·100·60일선, 노란 추세선과 함께 써도 꾸준히 벌지 못함 → 숏 대신 '쉬기'
def big_regime(d1: pd.DataFrame) -> dict[str, Any]:
    d = d1[d1["complete"]].reset_index(drop=True)
    c = d["close"]
    ma50, ma200 = c.rolling(50, min_periods=50).mean(), c.rolling(200, min_periods=200).mean()
    if not np.isfinite(ma200.iat[-1]):
        return dict(up=None, label="판정 불가 (일봉 부족)")
    up = bool(ma50.iat[-1] > ma200.iat[-1])
    # 언제부터 이 흐름인지
    st = (ma50 > ma200).to_numpy()
    k = len(st) - 1
    while k > 0 and st[k - 1] == st[-1] and np.isfinite(ma200.iat[k - 1]):
        k -= 1
    since = pd.to_datetime(d["ts_utc"].iat[k], unit="s", utc=True).tz_convert("America/New_York").strftime("%Y-%m-%d")
    return dict(up=up, label="상승" if up else "하락", ma50=round(float(ma50.iat[-1]), 4), ma200=round(float(ma200.iat[-1]), 4),
                close=round(float(c.iat[-1]), 4), above200=bool(c.iat[-1] > ma200.iat[-1]), since=since,
                gap_pct=round(float((ma50.iat[-1] / ma200.iat[-1] - 1) * 100), 2))


# ------------------------------------------------------------------ 주요 추세선 (사람이 긋는 방식, 12-16 연구: research_major_tl)
# 큰 꼭지(뒤로 더 높은 고가가 없는 스윙 고점)에서 낮아진 스윙 고점들을 잇는 하락 추세선 · 아직 종가로 안 깨진 선 · 닿은 고점이 많은 선
# 1시간봉 2년: 고점 3개 이상 닿은 선 돌파 → 사다리 매도 시 1회 +0.67R (지금 사다리 +0.35R), 3종목·앞뒤 모두 플러스
MAJOR_K, MAJOR_L = 12, 480          # 스윙 판정 좌우 12봉 · 최근 480봉(약 한 달) 안
MAJOR_ALERT_TOUCH = 3               # 알림·표시는 고점/저점 3번 이상 닿은 강한 선이 깨질 때만 (2번 닿은 선은 그리기만)


def major_down_line(h: np.ndarray, c: np.ndarray, atr: np.ndarray, k: int = MAJOR_K, L: int = MAJOR_L, min_touch: int = 2):
    """봉 t마다 t-1까지 자료로 그은 '주요 하락 추세선'의 t 위치 값 · 닿은 스윙 고점 수 · 시작점 · 기울기."""
    n = len(h)
    val = np.full(n, np.nan); touch = np.zeros(n, int); anc = np.full(n, -1); slope = np.full(n, np.nan)
    piv: list[int] = []
    for t in range(2 * k + 2, n):
        i = t - 1 - k
        if h[i] == h[i - k:i + k + 1].max():
            piv.append(i)
        P = [p for p in piv if p >= t - L]
        if len(P) < 2:
            continue
        best = None
        for a in reversed(P):
            if a + 1 < t and h[a] < h[a + 1:t].max():
                continue                                   # 뒤로 더 높은 고가가 있으면 꼭지가 아님
            later = [b for b in P if b > a + k]
            if not later:
                continue
            sl = max((h[b] - h[a]) / (b - a) for b in later)
            if sl >= 0:
                continue
            line = h[a] + sl * (np.arange(a, t) - a)
            if (c[a:t] > line + 1e-12).any():
                continue                                   # 이미 종가로 깨진 선
            tol = 0.3 * np.nanmedian(atr[max(0, t - 50):t])
            tc = sum(1 for p in P if p >= a and abs(h[p] - (h[a] + sl * (p - a))) <= tol)
            cand = (tc, -a, a, sl)
            if tc >= min_touch and (best is None or cand > best):
                best = cand
        if best:
            tc, _, a, sl = best
            val[t], touch[t], anc[t], slope[t] = h[a] + sl * (t - a), tc, a, sl
    return val, touch, anc, slope


def run_major_tl(df: pd.DataFrame, spec: dict) -> dict[str, Any]:
    """주요 하락 추세선(저항) 돌파 · 주요 상승 추세선(지지) 이탈 — 참고 알림 + 차트 노란 선."""
    d = df[df["complete"]].reset_index(drop=True)
    h, l, c = (d[k].to_numpy(float) for k in ("high", "low", "close"))
    atr = d["atr"].to_numpy(float)
    ts = d["ts_utc"].to_numpy(np.int64)
    dec = spec["decimals"]
    dv, dt, da, ds = major_down_line(h, c, atr)
    K = 2 * float(np.nanmax(h))
    uv_m, ut, ua, us = major_down_line(K - l, K - c, atr)     # 위아래 뒤집어 같은 계산 = 상승 추세선(저가)
    uv, us = K - uv_m, -us
    events: list[dict] = []
    pc = np.r_[np.nan, c[:-1]]
    for t in range(1, len(c)):
        if np.isfinite(dv[t]) and np.isfinite(dv[t - 1]) and c[t] > dv[t] and pc[t] <= dv[t - 1] and dt[t] >= MAJOR_ALERT_TOUCH:
            a = da[t]
            events.append(dict(ts=int(ts[t]), bar_kst=d["time_kst"].iat[t], kind="M_UP", strategy="주요추세선", price=round(float(c[t]), dec), touches=int(dt[t]),
                               text=f"주요 하락 추세선({dv[t]:,.{dec}f} · {d['time_kst'].iat[a]} 꼭지 {h[a]:,.{dec}f}에서 시작 · 고점 {dt[t]}번 닿음) 위로 종가 마감 → "
                                    + "강한 선 돌파 (1시간봉 2년 시험: 돌파 뒤 사다리식으로 보유 시 1회 +0.67R)"))
        if np.isfinite(uv[t]) and np.isfinite(uv[t - 1]) and c[t] < uv[t] and pc[t] >= uv[t - 1] and ut[t] >= MAJOR_ALERT_TOUCH:
            a = ua[t]
            events.append(dict(ts=int(ts[t]), bar_kst=d["time_kst"].iat[t], kind="M_DN", strategy="주요추세선", price=round(float(c[t]), dec), touches=int(ut[t]),
                               text=f"주요 상승 추세선({uv[t]:,.{dec}f} · {d['time_kst'].iat[a]} 바닥 {l[a]:,.{dec}f}에서 시작 · 저점 {ut[t]}번 닿음) 아래로 종가 마감 → 보유 중이면 매도 점검"))
    # 금 노란선 24시간 규칙용: 3번+ 닿은 선을 깬 봉 전부 (바로 앞 봉에 선이 없었어도 포함 — 시험과 같은 조건)
    with np.errstate(invalid="ignore"):
        breaks = sorted([dict(ts=int(ts[t]), side=1, touches=int(dt[t]), line=float(dv[t]), price=float(c[t])) for t in np.flatnonzero((c > dv) & (dt >= MAJOR_ALERT_TOUCH))]
                        + [dict(ts=int(ts[t]), side=-1, touches=int(ut[t]), line=float(uv[t]), price=float(c[t])) for t in np.flatnonzero((c < uv) & (ut >= MAJOR_ALERT_TOUCH))],
                        key=lambda b: b["ts"])
    # 지금 살아 있는 선 (마지막 완성 봉까지 자료로 다음 봉 위치까지 연장)
    n = len(c)
    hh, cc, aa = np.r_[h, h[-1]], np.r_[c, c[-1]], np.r_[atr, atr[-1]]
    v2, t2, a2, s2 = major_down_line(hh[-(MAJOR_L + 60):], cc[-(MAJOR_L + 60):], aa[-(MAJOR_L + 60):])
    off = n + 1 - len(hh[-(MAJOR_L + 60):])
    lines = {}
    if np.isfinite(v2[-1]):
        a = int(a2[-1]) + off
        lines["down"] = dict(anchor_i=a, anchor_ts=int(ts[a]), anchor_val=float(h[a]), slope=float(s2[-1]), touches=int(t2[-1]),
                             now=round(float(h[a] + s2[-1] * (n - a)), dec))
    ll_, cc2 = np.r_[l, l[-1]], np.r_[c, c[-1]]
    v3, t3, a3, s3 = major_down_line((K - ll_)[-(MAJOR_L + 60):], (K - cc2)[-(MAJOR_L + 60):], aa[-(MAJOR_L + 60):])
    if np.isfinite(v3[-1]):
        a = int(a3[-1]) + off
        lines["up"] = dict(anchor_i=a, anchor_ts=int(ts[a]), anchor_val=float(l[a]), slope=float(-s3[-1]), touches=int(t3[-1]),
                           now=round(float(l[a] - s3[-1] * (n - a)), dec))
    state = dict(down=lines.get("down"), up=lines.get("up"), bar_seconds=3600, last_ts=int(ts[-1]))
    return dict(events=events, state=state, lines=lines, n=n, breaks=breaks)


# ------------------------------------------------------------------ 📐 추세선 돌파 전략 (12-16 연구: research_tl_more · research_tl_touch)
# 1시간봉: 고점 3번+ 닿은 노란 하락선 종가 돌파 + 일봉 큰 흐름 상승(50>200) + 1시간봉 정배열(5>25>75) → 매수 · 사다리 10-30-60 매도 · 비상 손절 4ATR
#   12-17 research_tl_compare (2024-07~ 3종목): 정배열 추가 전 69회 승률 42% 1회 +1.18R → 추가 후 44회 승률 55% +2.03R
#   (앞·뒤 절반 +2.78/+1.35R, 나스닥·금·원유 모두 개선) — 거름망 없는 돌파 +0.67R
# 일봉: 고점 2번+ 닿은 일봉 노란 하락선 돌파 + 큰 흐름 상승 → 매수 · 일봉 연노랑 상승선 이탈 매도 · 손절 1.5ATR
#   25년 3종목: 1회 +1.26R (135회), 세 시대 모두 플러스
TL_HOUR_LINES, TL_HOUR_STOP_ATR = (10, 30, 60), 4.0
TL_HOUR_ALIGN = (5, 25, 75)          # 1시간봉 이동평균 정배열 조건
TL_HOUR_RULE = "1시간봉: 고점 3번+ 닿은 노란 하락선 위로 종가 마감 + 일봉 큰 흐름 상승(50일선>200일선) + 1시간봉 정배열(5>25>75선) → 다음 봉 시가 매수 · 사다리 10→30→60선 매도 · 비상 손절 4 ATR"
TL_DAY_RULE = "일봉: 고점 2번+ 닿은 일봉 노란 하락선 위로 종가 마감 + 큰 흐름 상승 → 다음 날 시가 매수 · 일봉 연노랑 상승선 아래로 마감하면 매도 · 손절 1.5 ATR"


def regime_on_hours(d1: pd.DataFrame | None, ts_hour: np.ndarray) -> np.ndarray:
    """1시간봉 각 봉 시점에 완성돼 있던 일봉 기준 큰 흐름 상승(50일선 > 200일선)."""
    if d1 is None:
        return np.zeros(len(ts_hour), bool)
    d = d1[d1["complete"]].reset_index(drop=True)
    c = d["close"]
    up = (c.rolling(50, min_periods=50).mean() > c.rolling(200, min_periods=200).mean()).to_numpy()
    done = d["ts_utc"].to_numpy() + 18 * 3600
    i = np.searchsorted(done, ts_hour, side="right") - 1
    return np.where(i >= 0, up[np.clip(i, 0, None)], False).astype(bool)


def _tl_trade_loop(d: pd.DataFrame, spec: dict, P: str, label: str, buy: np.ndarray, exit_fn, stop_mult: float, bar_txt: list,
                   buy_text, sell_near_fn=None) -> tuple[list, list, Any, Any, Any]:
    o, l, c = (d[k].to_numpy(float) for k in ("open", "low", "close"))
    atr = d["atr"].to_numpy(float)
    ts = d["ts_utc"].to_numpy(np.int64)
    tick, tv, mtv, dec = spec["tick"], spec["tick_value"], spec["micro_tick_value"], spec["decimals"]
    events, trades = [], []

    def ev(i, kind, text, price, extra=None):
        e = dict(ts=int(ts[i]), bar_kst=bar_txt[i], kind=P + kind, text=text, price=round(float(price), dec), strategy=label, daily=P == "Z_")
        if kind == "BUY":
            e["atr"] = float(atr[i])
        if extra:
            e.update(extra)
        events.append(e)

    pos, pending_buy, pending_sell, was_near = None, None, None, False
    for i in range(1, len(c)):
        if pos is None:
            if pending_buy is not None:
                a = atr[pending_buy]
                pos = dict(entry=o[i], ei=i, entry_ts=int(ts[i]), stop=o[i] - stop_mult * a, risk=max(1.5 * a, tick * 5), stage=0)
                pending_buy = None
                was_near = False
            elif buy[i] and np.isfinite(atr[i]):
                pending_buy = i
                t_, extra = buy_text(i)
                ev(i, "BUY", t_ + f" · 손절 {c[i] - stop_mult * atr[i]:,.{dec}f}", c[i], extra)
            continue
        p = pos
        if pending_sell:
            p["exit"], p["why"], p["xi"] = o[i], pending_sell, i
            pending_sell = None
        elif (i > p["ei"] and o[i] <= p["stop"]) or l[i] <= p["stop"]:
            px = o[i] if (i > p["ei"] and o[i] <= p["stop"]) else p["stop"]
            p["exit"], p["why"], p["xi"] = px, "손절", i
            ev(i, "STOP", f"손절선({p['stop']:,.{dec}f}) 도달 → 정리", px)
        else:
            out = exit_fn(i, p)
            if out:
                pending_sell = "매도"
                ev(i, "SELL", out, c[i])
            elif sell_near_fn:
                nr = sell_near_fn(i, p)
                if nr and not was_near:
                    ev(i, "SELL_NEAR", nr, c[i])
                was_near = bool(nr)
        if "exit" in p:
            raw_ticks = (p["exit"] - p["entry"]) / tick - 2 - (1 if p["why"] == "손절" else 0)
            trades.append(dict(entry_ts=p["entry_ts"], exit_ts=int(ts[p["xi"]]), entry=p["entry"],
                               r=(raw_ticks * tv - spec["comm_std"]) / (p["risk"] / tick * tv), micro=raw_ticks * mtv - spec["comm_micro"], why=p["why"]))
            pos = None
    return events, trades, pos, pending_buy, pending_sell


def run_tl_hour(df: pd.DataFrame, spec: dict, d1: pd.DataFrame | None) -> dict[str, Any]:
    d = df[df["complete"]].reset_index(drop=True)
    h, c = d["high"].to_numpy(float), d["close"].to_numpy(float)
    atr = d["atr"].to_numpy(float)
    dv, dt, da, _ = major_down_line(h, c, atr)
    up = regime_on_hours(d1, d["ts_utc"].to_numpy())
    pc = np.r_[np.nan, c[:-1]]
    ma_a = [d["close"].rolling(w, min_periods=w).mean().to_numpy() for w in TL_HOUR_ALIGN]
    with np.errstate(invalid="ignore"):
        aligned = np.nan_to_num(((ma_a[0] > ma_a[1]) & (ma_a[1] > ma_a[2])).astype(float)).astype(bool)
        buy = np.nan_to_num(((c > dv) & (pc <= np.r_[np.nan, dv[:-1]]) & (dt >= 3) & up).astype(float)).astype(bool) & aligned
    cs = d["close"]
    lines = [cs.rolling(w, min_periods=w).mean().to_numpy() for w in TL_HOUR_LINES]
    dec = spec["decimals"]
    bar_txt = d["time_kst"].tolist()

    def stage_of(i, p):
        st = 0
        while st + 1 < len(lines) and lines[st][i] >= lines[st + 1][i]:
            st += 1
        p["stage"] = max(p["stage"], st)
        return lines[p["stage"]][i]

    def exit_fn(i, p):
        ln = stage_of(i, p)
        if np.isfinite(ln) and c[i] < ln:
            return f"종가가 사다리 매도선({TL_HOUR_LINES[p['stage']]}선 {ln:,.{dec}f}) 아래 → 다음 봉 시가 매도"
        return None

    def near_fn(i, p):
        ln = lines[p["stage"]][i]
        if np.isfinite(ln) and (c[i] - ln) / atr[i] <= 0.3 and c[i] < pc[i]:
            return f"가격이 사다리 매도선({TL_HOUR_LINES[p['stage']]}선 {ln:,.{dec}f}) 바로 위까지 내려옴 → 아래로 마감하면 매도"
        return None

    def buy_text(i):
        a = da[i]
        return (f"⭐ 상급 돌파: 노란 하락선({dv[i]:,.{dec}f} · {bar_txt[a]} 꼭지 {h[a]:,.{dec}f}에서 시작 · 고점 {dt[i]}번 닿음) 위로 종가 마감 + 일봉 큰 흐름 상승 "
                f"+ 1시간봉 정배열(5>25>75선) → 다음 봉 시가 매수 (사다리 10→30→60선 매도)", dict(touches=int(dt[i])))

    events, trades, pos, pb, ps = _tl_trade_loop(d, spec, "Y_", "추세선1h", buy, exit_fn, TL_HOUR_STOP_ATR, bar_txt, buy_text, near_fn)
    last = len(c) - 1
    if pos is not None:
        px = float(df["close"].iat[-1])
        ln = lines[pos["stage"]][last]
        state = dict(status="보유", entry=round(pos["entry"], dec), entry_kst=bar_txt[pos["ei"]], stop=round(pos["stop"], dec),
                     stage=f"{TL_HOUR_LINES[pos['stage']]}선 ({pos['stage'] + 1}단계)", line=round(float(ln), dec) if np.isfinite(ln) else None,
                     r_now=round((px - pos["entry"]) / pos["risk"], 2), micro_now=round((px - pos["entry"]) / spec["tick"] * spec["micro_tick_value"], 1), pending=ps)
    elif pb is not None:
        state = dict(status="매수 신호", note="다음 봉 시가 매수 예정", ref=round(c[pb], dec))
    else:
        state = dict(status="없음", regime_up=bool(up[last]), aligned=bool(aligned[last]), line=round(float(dv[last]), dec) if np.isfinite(dv[last]) else None, touches=int(dt[last]))
    return dict(events=events, trades=trades, state=state, buy_ts={e["ts"] for e in events if e["kind"] == "Y_BUY"})


def run_tl_day(d1: pd.DataFrame, spec: dict) -> dict[str, Any]:
    d = d1[d1["complete"]].reset_index(drop=True)
    h, l, c = (d[k].to_numpy(float) for k in ("high", "low", "close"))
    atr = d["atr"].to_numpy(float)
    dv, dt, da, _ = major_down_line(h, c, atr, 5, 250)
    K = 2 * float(np.nanmax(h))
    uv, ut, _, _ = major_down_line(K - l, K - c, atr, 5, 250)
    uv = K - uv
    cs = d["close"]
    up = (cs.rolling(50, min_periods=50).mean() > cs.rolling(200, min_periods=200).mean()).to_numpy()
    pc = np.r_[np.nan, c[:-1]]
    puv = np.r_[np.nan, uv[:-1]]
    with np.errstate(invalid="ignore"):
        buy = np.nan_to_num(((c > dv) & (pc <= np.r_[np.nan, dv[:-1]]) & (dt >= 2) & up).astype(float)).astype(bool)
    dec = spec["decimals"]
    bar_txt = (pd.to_datetime(d["ts_utc"], unit="s", utc=True).dt.tz_convert("America/New_York").dt.strftime("%m-%d") + " 일봉").tolist()

    def exit_fn(i, p):
        if np.isfinite(uv[i]) and np.isfinite(puv[i]) and c[i] < uv[i] and pc[i] >= puv[i]:
            return f"종가가 일봉 연노랑 상승선({uv[i]:,.{dec}f} · 저점 {ut[i]}번 닿음) 아래 → 다음 날 시가 매도"
        return None

    def near_fn(i, p):
        if np.isfinite(uv[i]) and (c[i] - uv[i]) / atr[i] <= 0.3 and c[i] < pc[i] and c[i] >= uv[i]:
            return f"가격이 일봉 연노랑 상승선({uv[i]:,.{dec}f}) 바로 위까지 내려옴 → 아래로 마감하면 매도"
        return None

    def buy_text(i):
        a = da[i]
        return (f"일봉 노란 하락선({dv[i]:,.{dec}f} · {bar_txt[a]} 꼭지 {h[a]:,.{dec}f}에서 시작 · 고점 {dt[i]}번 닿음) 위로 종가 마감 + 큰 흐름 상승 "
                f"→ 다음 날 시가 매수 (일봉 연노랑 상승선 이탈 때 매도)", dict(touches=int(dt[i])))

    events, trades, pos, pb, ps = _tl_trade_loop(d, spec, "Z_", "추세선일봉", buy, exit_fn, 1.5, bar_txt, buy_text, near_fn)
    last = len(c) - 1
    if pos is not None:
        px = float(c[-1])
        state = dict(status="보유", entry=round(pos["entry"], dec), entry_kst=bar_txt[pos["ei"]], stop=round(pos["stop"], dec),
                     stage="일봉 연노랑 상승선", line=round(float(uv[last]), dec) if np.isfinite(uv[last]) else None,
                     r_now=round((px - pos["entry"]) / pos["risk"], 2), micro_now=round((px - pos["entry"]) / spec["tick"] * spec["micro_tick_value"], 1), pending=ps)
    elif pb is not None:
        state = dict(status="매수 신호", note="다음 날 시가 매수 예정", ref=round(c[pb], dec))
    else:
        state = dict(status="없음", regime_up=bool(up[last]), line=round(float(dv[last]), dec) if np.isfinite(dv[last]) else None, touches=int(dt[last]))
    return dict(events=events, trades=trades, state=state)


def run_bigtrend(df: pd.DataFrame, spec: dict) -> dict[str, Any]:
    """🌊 큰 추세 참고 알림 (매매 기록 없음): 180일 상단 추세선 돌파 + 200일선 위·상승 → 시작, 180일 하단 추세선 이탈 → 끝."""
    d = df[df["complete"]].reset_index(drop=True)
    c = d["close"].to_numpy(float)
    atr = d["atr"].to_numpy(float)
    m200 = d["close"].rolling(200, min_periods=200).mean().to_numpy()
    m200_10 = np.r_[np.full(10, np.nan), m200[:-10]]
    up, dn = daily_trendlines(d)
    ts = d["ts_utc"].to_numpy(np.int64)
    bar_txt = (pd.to_datetime(d["ts_utc"], unit="s", utc=True).dt.tz_convert("America/New_York").dt.strftime("%m-%d") + " 일봉").tolist()
    dec = spec["decimals"]
    n = len(c)
    events: list[dict] = []
    on, on_i, was_near = False, None, False
    for i in range(1, n):
        bull = np.isfinite(m200_10[i]) and c[i] > m200[i] and m200[i] > m200_10[i]
        if not on:
            if bull and np.isfinite(up[i]) and np.isfinite(up[i - 1]) and c[i] > up[i] and c[i - 1] <= up[i - 1]:
                on, on_i = True, i
                events.append(dict(ts=int(ts[i]), bar_kst=bar_txt[i], kind="T_START", strategy="큰추세", daily=True, price=round(float(c[i]), dec),
                                   text=f"종가가 180일 상단 추세선({up[i]:,.{dec}f}) 위로 돌파 + 200일선 위·상승 → 큰 추세가 시작될 수 있음 "
                                        f"(끝 기준: 180일 하단 추세선 {dn[i]:,.{dec}f} 아래 마감)"))
                was_near = False
            else:
                nr = bull and np.isfinite(up[i]) and c[i] <= up[i] and (up[i] - c[i]) / atr[i] <= 0.3 and c[i] > c[i - 1]
                if nr and not was_near:
                    events.append(dict(ts=int(ts[i]), bar_kst=bar_txt[i], kind="T_NEAR", strategy="큰추세", daily=True, price=round(float(c[i]), dec),
                                       text=f"180일 상단 추세선({up[i]:,.{dec}f}) 바로 아래까지 올라옴 (200일선 위·상승) → 위로 마감하면 큰 추세 시작 알림"))
                was_near = bool(nr)
        elif np.isfinite(dn[i]) and c[i] < dn[i]:
            on = False
            gain = (c[i] / c[on_i] - 1) * 100
            events.append(dict(ts=int(ts[i]), bar_kst=bar_txt[i], kind="T_END", strategy="큰추세", daily=True, price=round(float(c[i]), dec),
                               text=f"종가가 180일 하단 추세선({dn[i]:,.{dec}f}) 아래 → 큰 추세 끝 ({bar_txt[on_i]} 시작 뒤 {gain:+.1f}%)"))
    last = n - 1
    if on:
        state = dict(status="진행 중", since=bar_txt[on_i], start_px=round(float(c[on_i]), dec), gain_pct=round((c[last] / c[on_i] - 1) * 100, 1),
                     end_line=round(float(dn[last]), dec) if np.isfinite(dn[last]) else None)
    else:
        state = dict(status="없음", up_line=round(float(up[last]), dec) if np.isfinite(up[last]) else None,
                     dist_pct=round((c[last] / up[last] - 1) * 100, 2) if np.isfinite(up[last]) else None,
                     bull=bool(np.isfinite(m200_10[last]) and c[last] > m200[last] and m200[last] > m200_10[last]))
    starts = [e for e in events if e["kind"] == "T_START"]
    return dict(events=events, state=state, n_starts=len(starts))


def bt_summary(trades: list[dict]) -> dict[str, Any]:
    if not trades:
        return dict(n=0)
    r = np.array([t["r"] for t in trades]); u = np.array([t["micro"] for t in trades])
    cum = np.cumsum(u)
    return dict(n=len(r), win=round(float((u > 0).mean() * 100), 1), avg_r=round(float(r.mean()), 3),
                micro_total=round(float(u.sum())), micro_mdd=round(float(np.max(np.maximum.accumulate(np.r_[0, cum]) - np.r_[0, cum]))),
                since=pd.to_datetime(trades[0]["entry_ts"] + KST_OFFSET, unit="s").strftime("%Y-%m-%d"))


# ------------------------------------------------------------------ 차트 자료
def chart_payload(df: pd.DataFrame, events: list[dict], bars: int, dec: int, month_bars: int = 480) -> dict[str, Any]:
    v = df.iloc[-bars:].reset_index(drop=True)
    t = (v["ts_utc"] + KST_OFFSET).astype(int).tolist()
    rnd = lambda x: None if not np.isfinite(x) else round(float(x), dec + 1)  # noqa: E731
    out = dict(candles=[dict(time=t[i], open=rnd(v["open"][i]), high=rnd(v["high"][i]), low=rnd(v["low"][i]), close=rnd(v["close"][i]))
                        for i in range(len(v))])
    for w in (20, 60, 200):
        arr = v[f"ma{w}"].to_numpy(float)
        out[f"ma{w}"] = [dict(time=t[i], value=rnd(arr[i])) for i in range(len(v)) if np.isfinite(arr[i])]
    # 현재 추세선 (단기 20봉 · 장기 150봉)
    full_h, full_l = df["high"].to_numpy(float), df["low"].to_numpy(float)
    n = len(df)
    lines = []
    colors = {20: ("#ffb74d", "#ba68c8"), 150: ("#2979ff", "#00e676"), month_bars: ("#ff4081", "#f48fb1")}
    for label, w in (("단기", 20), ("장기", 150), ("최장기(1달)", month_bars)):
        for kind, vals, color in (("upper", full_h, colors[w][0]), ("lower", full_l, colors[w][1])):
            r = fit_line(vals, n, w, kind)
            if not r:
                continue
            p1, _, slope, _ = r
            if n - p1 > bars:
                continue
            ts_all = (df["ts_utc"] + KST_OFFSET).astype(int).to_numpy()
            lines.append(dict(label=f"{label} {'상단' if kind == 'upper' else '하단'}", color=color, width=3 if w == month_bars else 2, dashed=(w == month_bars),
                              points=[dict(time=int(ts_all[p1]), value=rnd(vals[p1])),
                                      dict(time=int(ts_all[-1]), value=rnd(vals[p1] + slope * (n - 1 - p1)))]))
    out["trendlines"] = lines
    t0 = t[0]
    mk = {"BUY": ("belowBar", "#00e676", "arrowUp", "매수"), "HALF": ("aboveBar", "#ffd54f", "arrowDown", "절반"),
          "SELL_ALL": ("aboveBar", "#ffd54f", "arrowDown", "매도"), "SELL_REST": ("aboveBar", "#ff5252", "arrowDown", "나머지"),
          "STOP": ("aboveBar", "#ff1744", "square", "손절"),
          "L_BUY": ("belowBar", "#40c4ff", "arrowUp", "사다리 매수"), "L_SELL": ("aboveBar", "#ff80ab", "arrowDown", "사다리 매도"),
          "L_STOP": ("aboveBar", "#ff1744", "square", "사다리 손절"),
          "R_BUY": ("belowBar", "#b388ff", "arrowUp", "120회복 매수"), "R_SELL": ("aboveBar", "#ea80fc", "arrowDown", "120회복 매도"),
          "R_STOP": ("aboveBar", "#ff1744", "square", "120회복 손절"),
          "S_SHORT": ("aboveBar", "#ff6d00", "arrowDown", "숏"), "S_COVER": ("belowBar", "#76ff03", "arrowUp", "되사기"),
          "S_STOP": ("belowBar", "#ff1744", "square", "숏 손절"),
          "M_UP": ("belowBar", "#ffd600", "arrowUp", "추세선 돌파"),
          "Y_BUY": ("belowBar", "#ffd600", "arrowUp", "⭐추세선 매수"), "Y_SELL": ("aboveBar", "#ffab00", "arrowDown", "추세선 매도"),
          "Y_STOP": ("aboveBar", "#ff1744", "square", "추세선 손절"), "M_DN": ("aboveBar", "#ffd600", "arrowDown", "추세선 이탈")}
    out["markers"] = [dict(time=e["ts"] + KST_OFFSET, position=mk[e["kind"]][0], color=mk[e["kind"]][1], shape=mk[e["kind"]][2],
                           text=mk[e["kind"]][3]) for e in events if e["ts"] + KST_OFFSET >= t0 and e["kind"] in mk]
    return out


LONG_5M_BARS = 40000      # 긴 차트 5분봉 최대 개수 (약 7달)


def resample_bars(df: pd.DataFrame, seconds: int) -> pd.DataFrame:
    """짧은 봉을 묶어 긴 봉으로 (5분봉 → 15분봉)"""
    g = df.assign(ts_utc=df["ts_utc"] // seconds * seconds).groupby("ts_utc", sort=True)
    return g.agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"), volume=("volume", "sum")).reset_index()


def long_payload(df: pd.DataFrame, events: list[dict], bars: int, dec: int, month_bars: int) -> dict[str, Any]:
    """긴 기간 차트: 용량을 줄이려고 봉을 열별 숫자 목록으로 (이동평균선은 화면에서 계산)"""
    cp = chart_payload(df, events, bars, dec, month_bars=month_bars)
    cs = cp["candles"]
    return dict(t=[c["time"] for c in cs], **{k[0]: [c[k] for c in cs] for k in ("open", "high", "low", "close")},
                trendlines=cp["trendlines"], markers=cp["markers"])


def analyze_symbol(spec: dict, store: Path, prev_rolls: list[dict]) -> tuple[dict, dict, list[dict], list[dict]]:
    sym = spec["symbol"]
    safe = sym.replace("=", "_")
    raw60 = merge_store(store / "continuous" / f"{safe}_60m.csv", yahoo_history(sym, "730d", "60m"), 30000)
    if raw60.empty:
        raise RuntimeError(f"{sym} 시세를 받지 못했습니다")
    rolls = detect_rolls(spec, raw60, store, prev_rolls)
    adj60, applied = apply_rolls(raw60, rolls)
    df60 = indicators(adj60, 3600)
    res = run_rules(df60, spec)
    lad = run_ladder(df60, spec, "gc") if sym in LADDER_SYMBOLS else None
    rec = run_ladder(df60, spec, "reclaim") if sym in RECLAIM_SYMBOLS else None
    sh = brk = None
    d1 = None
    if True:   # 일봉: 일봉 전략들 + 큰 흐름(50일선·200일선) 판정
        dd = yahoo_history(sym, "2y", "1d")
        if len(dd) > 230:
            d1 = indicators(dd, 18 * 3600)   # 일봉 = 뉴욕 0시 표기, 17시 마감 → 18시 뒤 완성
    if SHORT_MODE.get(sym) == "hourly":
        sh = run_short(df60, spec, "hourly")
    elif SHORT_MODE.get(sym) == "daily" and d1 is not None:
        sh = run_short(d1, spec, "daily")
    if sym in BREAKOUT_SYMBOLS and d1 is not None:
        brk = run_breakout(d1, spec)
    big = run_bigtrend(d1, spec) if sym in BIGTREND_SYMBOLS and d1 is not None else None
    rev = run_reversal(d1, spec) if sym in REVERSAL_SYMBOLS and d1 is not None else None
    dip = run_dip(d1, spec) if sym in DIP_SYMBOLS and d1 is not None else None
    mtl = run_major_tl(df60, spec)
    regime = big_regime(d1) if d1 is not None else None
    tlh = run_tl_hour(df60, spec, d1)
    tld = run_tl_day(d1, spec) if d1 is not None else None
    # 상급 돌파는 전략 매수 신호(Y_BUY)로 알리므로 같은 봉의 참고 알림(M_UP)은 뺌
    mtl["events"] = [e for e in mtl["events"] if not (e["kind"] == "M_UP" and e["ts"] in tlh["buy_ts"])]
    extra_events = (lad["events"] if lad else []) + (rec["events"] if rec else [])
    # 1분봉·5분봉 수집 (나중에 진입 타점 연구용, 월물 보정 전 원래 가격, 압축 저장)
    raw5 = pd.DataFrame()
    for iv, per, lim in (("1m", "7d", 250000), ("5m", "60d", 80000)):
        try:
            got = merge_store(store / "continuous" / f"{safe}_{iv}.csv.gz", yahoo_history(sym, per, iv), lim)
            if iv == "5m":
                raw5 = got
        except Exception:
            pass
    raw15 = yahoo_history(sym, "60d", "15m")
    adj15, _ = apply_rolls(raw15, rolls) if not raw15.empty else (raw15, [])
    df15 = indicators(adj15, 900) if not adj15.empty else pd.DataFrame()

    month_lines = {}
    n60 = len(df60)
    for kind, col in (("upper", "high"), ("lower", "low")):
        r = fit_line(df60[col].to_numpy(float), n60, 480, kind)
        if r:
            month_lines[kind] = round(r[3], spec["decimals"])
    last = df60.iloc[-1]
    sess = df60[df60["session"] == last["session"]]
    day_open = float(sess["open"].iat[0]) if len(sess) else float(df60["close"].iat[-2])
    summary = dict(
        symbol=sym, code=spec["code"], micro=spec["micro"], name=spec["name"], icon=spec["icon"],
        exit_rule=("기울기 꺾이면 절반 → 200일선 아래 마감이면 나머지" if spec["exit_mode"] == "half" else "기울기 꺾이면 전부 매도") + ("" if sym in SLOPE_ALERT_SYMBOLS else " · 🔕 알림 꺼짐(사다리·120선 회복만 알림)"),
        slope_alert=sym in SLOPE_ALERT_SYMBOLS,
        price=round(float(last["close"]), spec["decimals"]), time_kst=str(last["time_kst"]),
        live_partial=not bool(last["complete"]),
        day_chg_pct=round((float(last["close"]) / day_open - 1) * 100, 2),
        ma20=round(float(last["ma20"]), spec["decimals"]), ma60=round(float(last["ma60"]), spec["decimals"]),
        ma200=round(float(last["ma200"]), spec["decimals"]),
        state=res["state"], backtest=bt_summary(res["trades"]),
        month_lines=month_lines,
        atr=round(float(last["atr"]), spec["decimals"] + 1),
        tick=spec["tick"], tick_value=spec["tick_value"], micro_tick_value=spec["micro_tick_value"],
        comm_std=spec["comm_std"], comm_micro=spec["comm_micro"], exit_mode=spec["exit_mode"],
        risk_micro=round(max(float(last["atr"]) * 1.5, spec["tick"] * 5) / spec["tick"] * spec["micro_tick_value"] + 2 * spec["micro_tick_value"] + spec["comm_micro"], 1),
        risk_std=round(max(float(last["atr"]) * 1.5, spec["tick"] * 5) / spec["tick"] * spec["tick_value"] + 2 * spec["tick_value"] + spec["comm_std"], 1),
        recent_events=res["events"][-12:][::-1],
        recent_trades=[dict(entry_kst=pd.to_datetime(t["entry_ts"] + KST_OFFSET, unit="s").strftime("%m-%d %H:%M"),
                            exit_kst=pd.to_datetime(t["exit_ts"] + KST_OFFSET, unit="s").strftime("%m-%d %H:%M"),
                            r=round(t["r"], 2), micro=round(t["micro"], 1)) for t in res["trades"][-10:][::-1]],
        rolls=[dict(time_kst=pd.to_datetime(e["ts_utc"] + KST_OFFSET, unit="s").strftime("%Y-%m-%d %H:%M"),
                    spread=round(e["spread"], spec["decimals"]), method=e["method"]) for e in applied][-6:],
    )
    if sh and SHORT_MODE.get(sym) == "hourly":
        extra_events += sh["events"]          # 1시간봉 숏만 차트 표시 (일봉 숏은 표 · 알림으로)
    extra_events += mtl["events"] + tlh["events"]
    charts = {"60m": chart_payload(df60, res["events"] + extra_events, 1100, spec["decimals"], month_bars=480)}
    # 주요 추세선 (노란 선): 시작 꼭지/바닥 → 다음 봉 위치까지
    c60 = df60[df60["complete"]].reset_index(drop=True)
    t_kst = (c60["ts_utc"] + KST_OFFSET).astype(int).to_numpy()
    long = {"60m": long_payload(df60, res["events"] + extra_events, len(df60), spec["decimals"], 480)}
    for lines, first_shown in ((charts["60m"]["trendlines"], charts["60m"]["candles"][0]["time"]), (long["60m"]["trendlines"], long["60m"]["t"][0])):
        for key, label, color, dashed in (("down", "주요 하락 추세선", "#ffd600", False), ("up", "주요 상승 추세선", "#fff59d", True)):
            ln = mtl["lines"].get(key)
            if not ln:
                continue
            a, sl = ln["anchor_i"], ln["slope"]
            i0 = a if t_kst[a] >= first_shown else int(np.searchsorted(t_kst, first_shown))
            v0 = ln["anchor_val"] + sl * (i0 - a)
            last_i = len(t_kst) - 1
            lines.append(dict(label=f"{label} (닿음 {ln['touches']})", color=color, width=3, dashed=dashed,
                              points=[dict(time=int(t_kst[i0]), value=round(float(v0), spec["decimals"] + 1)),
                                      dict(time=int(t_kst[last_i]), value=round(float(ln["anchor_val"] + sl * (last_i - a)), spec["decimals"] + 1))]))   # 약 7주, 최장기선=1달(약 480봉)
    if not df15.empty:
        charts["15m"] = chart_payload(df15, [], 2400, spec["decimals"], month_bars=1900)   # 약 1달
    try:      # 긴 차트용 15분봉·5분봉 (15분봉은 야후 60일보다 앞부분을 모아 둔 5분봉으로 채움). 실패해도 신호 계산은 계속
        if not raw5.empty:
            old15 = resample_bars(raw5, 900)
            if not raw15.empty:
                old15 = old15[old15["ts_utc"] < raw15["ts_utc"].iloc[0]]
            for iv, raw, sec, bars, month in (("15m", pd.concat([old15, raw15], ignore_index=True), 900, 20000, 1900), ("5m", raw5, 300, LONG_5M_BARS, 5700)):
                long[iv] = long_payload(indicators(apply_rolls(raw, rolls)[0], sec), [], bars, spec["decimals"], month)
    except Exception as e:
        print(f"긴 차트 만들기 실패 {sym}: {e}")
    summary["chart_days"] = {iv: int((x["t"][-1] - x["t"][0]) // 86400) for iv, x in long.items()}
    charts["long"] = long
    summary["_trades_all"] = res["trades"]
    if sym == "GC=F":     # 🥇📐 금 노란선 24시간 (gold_line.py)
        summary["_gold_line"] = dict(ts=[int(x) for x in df60["ts_utc"]], open=[float(x) for x in df60["open"]],
                                     breaks=[dict(b, same=b["side"] > 0 and b["ts"] in tlh["buy_ts"]) for b in mtl["breaks"]])
    if lad:
        summary["ladder"] = dict(state=lad["state"], backtest=bt_summary(lad["trades"]), recent_events=lad["events"][-10:][::-1],
                                 rule="준비(주가>5선>40선>20선) 뒤 20선↗40선 골든크로스 매수 · 매도선 30→100→250 계단식 · 비상 손절 4 ATR")
        summary["_ladder_trades"] = lad["trades"]
    if rec:
        summary["reclaim"] = dict(state=rec["state"], backtest=bt_summary(rec["trades"]), recent_events=rec["events"][-10:][::-1],
                                  rule=f"120선 아래 {RECLAIM_BELOW}봉 이상 → 돌파 후 {RECLAIM_HOLD}봉 버티면 매수 · 매도선 30→100→250 계단식 · 비상 손절 4 ATR")
        summary["_reclaim_trades"] = rec["trades"]
    if sh:
        summary["short"] = dict(state=sh["state"], backtest=bt_summary(sh["trades"]), recent_events=sh["events"][-10:][::-1],
                                rule=SHORT_RULE[SHORT_MODE[sym]], mode=SHORT_MODE[sym])
        summary["_short_trades"] = sh["trades"]
        if SHORT_MODE.get(sym) == "daily":
            extra_events = extra_events + sh["events"]
    if brk:
        summary["breakout"] = dict(state=brk["state"], backtest=bt_summary(brk["trades"]), recent_events=brk["events"][-10:][::-1], rule=BREAKOUT_RULE)
        summary["_breakout_trades"] = brk["trades"]
        extra_events = extra_events + brk["events"]          # 일봉이라 1시간봉 차트에는 표시 안 함 (표 · 알림)
    summary["regime"] = regime
    summary["tl_hour"] = dict(state=tlh["state"], backtest=bt_summary(tlh["trades"]), recent_events=tlh["events"][-10:][::-1], rule=TL_HOUR_RULE)
    summary["_tl_hour_trades"] = tlh["trades"]
    if tld:
        summary["tl_day"] = dict(state=tld["state"], backtest=bt_summary(tld["trades"]), recent_events=tld["events"][-10:][::-1], rule=TL_DAY_RULE)
        summary["_tl_day_trades"] = tld["trades"]
        extra_events = extra_events + tld["events"]
    summary["majortl"] = dict(state=mtl["state"], recent_events=mtl["events"][-10:][::-1],
                              rule="큰 꼭지에서 낮아진 고점들을 잇는 하락 추세선(노랑) 위로 1시간봉 종가 마감 → 돌파 알림 · 바닥에서 높아진 저점들을 잇는 상승 추세선(연노랑 점선) 아래로 → 이탈 알림")
    if dip:
        summary["dip"] = dict(state=dip["state"], backtest=bt_summary(dip["trades"]), recent_events=dip["events"][-10:][::-1], rule=DIP_RULE)
        summary["_dip_trades"] = dip["trades"]
        extra_events = extra_events + dip["events"]
    if rev:
        summary["reversal"] = dict(state=rev["state"], backtest=bt_summary(rev["trades"]), recent_events=rev["events"][-10:][::-1], rule=REVERSAL_RULE)
        summary["_reversal_trades"] = rev["trades"]
        extra_events = extra_events + rev["events"]          # 일봉 → 1시간봉 차트엔 표시 안 함
    if big:
        summary["bigtrend"] = dict(state=big["state"], recent_events=big["events"][-10:][::-1], rule=BIGTREND_RULE, n_starts=big["n_starts"])
        extra_events = extra_events + big["events"]
    return summary, charts, rolls, res["events"] + extra_events
