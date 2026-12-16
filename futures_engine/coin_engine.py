"""🪙 코인 노란 추세선 전략 (1시간봉) — 비트코인·이더리움·솔라나·리플·BNB (바이낸스 공개 시세).

매수: 고점 3번+ 닿은 노란 하락선(큰 꼭지에서 낮아진 스윙 고점들을 잇는 안 깨진 선, 좌우 12봉 · 최근 480봉) 위로 1시간봉 종가 마감 → 다음 봉 시가
매도: 사다리 10 → 30 → 60선 (한 번 올라간 단계 유지) · 비상 손절 4 ATR
근거 (research_tl_coin_stock, 2023-01~2026-11): 473회 1회 +0.80R(수수료 한쪽 0.04%) / +0.68R(0.1%) · 2023·2024·2025·2026 모두 플러스 · 5종목 모두 플러스
  코인은 큰 흐름(50일선>200일선) 거름망을 붙이면 오히려 나빠서 넣지 않음
"""

from __future__ import annotations

import time
from typing import Any

import httpx
import numpy as np
import pandas as pd

from futures_engine.engine import KST_OFFSET, major_down_line

COINS = [dict(symbol="BTCUSDT", code="BTC", name="비트코인", icon="₿", decimals=1), dict(symbol="ETHUSDT", code="ETH", name="이더리움", icon="Ξ", decimals=2),
         dict(symbol="SOLUSDT", code="SOL", name="솔라나", icon="◎", decimals=3), dict(symbol="XRPUSDT", code="XRP", name="리플", icon="✕", decimals=4),
         dict(symbol="BNBUSDT", code="BNB", name="BNB", icon="🔶", decimals=2)]
LADDER = (10, 30, 60)
STOP_ATR, COST = 4.0, 0.001          # 현물 수수료 한쪽 0.1%로 보수적으로 기록
RULE = ("1시간봉: 고점 3번+ 닿은 노란 하락선 위로 종가 마감 → 다음 봉 시가 매수 · 사다리 10→30→60선 매도 · 비상 손절 4 ATR "
        "(2023~2026 시험: 1회 +0.68~0.80R, 해마다·5종목 모두 플러스)")
API = "https://data-api.binance.vision/api/v3/klines"


def fetch_1h(symbol: str, bars: int = 2000) -> pd.DataFrame:
    rows, end = [], None
    while len(rows) < bars:
        params = dict(symbol=symbol, interval="1h", limit=1000)
        if end:
            params["endTime"] = end
        r = httpx.get(API, params=params, timeout=20)
        r.raise_for_status()
        k = r.json()
        if not k:
            break
        rows = k + rows
        end = k[0][0] - 1
        if len(k) < 1000:
            break
    df = pd.DataFrame(rows, columns=list(range(12)))
    out = pd.DataFrame({"ts_utc": (df[0].astype(np.int64) // 1000), "open": df[1].astype(float), "high": df[2].astype(float),
                        "low": df[3].astype(float), "close": df[4].astype(float), "close_ms": df[6].astype(np.int64)})
    out = out.drop_duplicates("ts_utc").sort_values("ts_utc").reset_index(drop=True)
    out["complete"] = out["close_ms"] < time.time() * 1000
    return out


def analyze_coin(cn: dict) -> dict[str, Any]:
    raw = fetch_1h(cn["symbol"])
    d = raw[raw["complete"]].reset_index(drop=True)
    o, h, l, c = (d[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    pc = np.r_[np.nan, c[:-1]]
    tr = np.fmax(np.fmax(h - l, np.abs(h - pc)), np.abs(l - pc))
    atr = pd.Series(tr).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean().to_numpy()
    dv, dt, da, _ = major_down_line(h, c, atr)
    ts = d["ts_utc"].to_numpy(np.int64)
    kst = pd.to_datetime(ts + KST_OFFSET, unit="s").strftime("%m-%d %H:%M").tolist()
    lines = [pd.Series(c).rolling(w, min_periods=w).mean().to_numpy() for w in LADDER]
    dec = cn["decimals"]
    with np.errstate(invalid="ignore"):
        buy = np.nan_to_num(((c > dv) & (pc <= np.r_[np.nan, dv[:-1]]) & (dt >= 3)).astype(float)).astype(bool)
    events, trades = [], []

    def ev(i, kind, text, price):
        events.append(dict(ts=int(ts[i]), bar_kst=kst[i], kind="C_" + kind, text=text, price=round(float(price), dec), strategy="코인추세선"))

    pos, pend_buy, pend_sell, was_near = None, None, False, False
    for i in range(500, len(c)):
        if pos is None:
            if pend_buy is not None:
                a = atr[pend_buy]
                pos = dict(entry=o[i], ei=i, entry_ts=int(ts[i]), stop=o[i] - STOP_ATR * a, risk=1.5 * a, stage=0)
                pend_buy, was_near = None, False
            elif buy[i] and np.isfinite(atr[i]):
                pend_buy = i
                a_ = da[i]
                ev(i, "BUY", f"노란 하락선({dv[i]:,.{dec}f} · {kst[a_]} 꼭지 {h[a_]:,.{dec}f}에서 시작 · 고점 {dt[i]}번 닿음) 위로 1시간봉 종가 마감 → 다음 봉 시가 매수 "
                             f"(사다리 10→30→60선 매도 · 비상 손절 {c[i] - STOP_ATR * atr[i]:,.{dec}f})", c[i])
            continue
        p = pos
        if pend_sell:
            p["exit"], p["why"], p["xi"] = o[i], "매도", i
            pend_sell = False
        elif (i > p["ei"] and o[i] <= p["stop"]) or l[i] <= p["stop"]:
            px = o[i] if (i > p["ei"] and o[i] <= p["stop"]) else p["stop"]
            p["exit"], p["why"], p["xi"] = px, "손절", i
            ev(i, "STOP", f"비상 손절선({p['stop']:,.{dec}f}) 도달 → 정리", px)
        else:
            st = 0
            while st + 1 < len(lines) and lines[st][i] >= lines[st + 1][i]:
                st += 1
            p["stage"] = max(p["stage"], st)
            ln = lines[p["stage"]][i]
            if np.isfinite(ln) and c[i] < ln:
                pend_sell = True
                ev(i, "SELL", f"종가가 사다리 매도선({LADDER[p['stage']]}선 {ln:,.{dec}f}) 아래 → 다음 봉 시가 매도", c[i])
            else:
                nr = np.isfinite(ln) and (c[i] - ln) / atr[i] <= 0.3 and c[i] < pc[i]
                if nr and not was_near:
                    ev(i, "SELL_NEAR", f"가격이 사다리 매도선({LADDER[p['stage']]}선 {ln:,.{dec}f}) 바로 위까지 내려옴 → 아래로 마감하면 매도", c[i])
                was_near = bool(nr)
        if "exit" in p:
            ret = p["exit"] / p["entry"] - 1 - 2 * COST
            trades.append(dict(entry_ts=p["entry_ts"], exit_ts=int(ts[p["xi"]]), entry=p["entry"], exit=p["exit"], ret_pct=ret * 100,
                               r=ret * p["entry"] / p["risk"], why=p["why"]))
            pos = None
    last = len(c) - 1
    price = float(raw["close"].iat[-1])
    if pos is not None:
        ln = lines[pos["stage"]][last]
        state = dict(status="보유", entry=round(pos["entry"], dec), entry_kst=kst[pos["ei"]], stop=round(pos["stop"], dec),
                     stage=f"{LADDER[pos['stage']]}선 ({pos['stage'] + 1}단계)", line=round(float(ln), dec) if np.isfinite(ln) else None,
                     pnl_pct=round((price / pos["entry"] - 1) * 100, 2), pending=pend_sell)
    elif pend_buy is not None:
        state = dict(status="매수 신호", note="다음 봉 시가 매수 예정", ref=round(c[pend_buy], dec))
    else:
        state = dict(status="없음", line=round(float(dv[last]), dec) if np.isfinite(dv[last]) else None, touches=int(dt[last]),
                     dist_pct=round((c[last] / dv[last] - 1) * 100, 2) if np.isfinite(dv[last]) else None)
    rr = np.array([t["r"] for t in trades])
    bt = dict(n=len(rr), win=round(float((rr > 0).mean() * 100), 1) if len(rr) else None, avg_r=round(float(rr.mean()), 2) if len(rr) else None,
              ret_sum=round(float(sum(t["ret_pct"] for t in trades)), 1),
              since=pd.to_datetime(ts[500] + KST_OFFSET, unit="s").strftime("%Y-%m-%d") if len(ts) > 500 else None)
    return dict(symbol=cn["symbol"], code=cn["code"], name=cn["name"], icon=cn["icon"], micro="현물", price=round(price, dec),
                time_kst=kst[last], state=state, backtest=bt, recent_events=events[-10:][::-1], rule=RULE, _events=events, _trades=trades)


def scan() -> list[dict]:
    out = []
    for cn in COINS:
        try:
            out.append(analyze_coin(cn))
        except Exception as exc:  # noqa: BLE001
            out.append(dict(code=cn["code"], name=cn["name"], icon=cn["icon"], error=str(exc), _events=[], _trades=[]))
    return out
