"""🪙 코인 전략 알림 (바이낸스 공개 시세) — 두 가지

① 🪙 노란 선 (1시간봉) — 체인링크
  매수: 고점 3번+ 닿은 노란 하락선(좌우 12봉 · 최근 480봉) 위로 1시간봉 종가 마감 & 200선 위 & MACD(12,26,9) 0선·시그널 위 → 다음 봉 시가
  근거: research_coin_switch · research_xrp_link_cmp — 체인링크 2019~2022 +32% · 2023~2026 +41% (두 기간 모두 플러스, 낙폭 작음)

② 📊 정배열 (4시간봉) — 비트코인 · 리플
  매수: 4시간봉 이동평균 5>60>40 (준비) → 40선이 60선 위로 (5>40>60 정배열) & 200선 위 & MACD 0선·시그널 위 → 다음 봉 시가
  근거: research_ma_cross_trade · research_ma_cross_oos · research_xrp_link_cmp (만들 때 안 본 2019~2022로 검증)
    비트코인 2019~2022 +814% (보유 +347%, 낙폭 −20% vs −77%) · 2023~2026 +34% (낙폭 −14% vs −67%)
    리플     2019~2022 +224% (보유 −3%) · 2023~2026 +285% (보유 +128%)
    이더리움·BNB·트론·솔라나·체인링크는 두 기간 중 한 번은 손실이라 뺌
  ⭐ 60선 상승 전환 (4시간봉 60선 5봉 기울기가 최근 20봉 안에 −에서 +로) — research_slope_marks (BTC·XRP 2018~ 122번):
    ⭐ 80번 1회 +8.7% vs 나머지 42번 +2.4% (2018~22 · 2023~ 모두, BTC·XRP 모두) · 매매 규칙은 같고 표시만

매도(공통): 산 시점의 장세로 정함 (BTC 일봉 종가가 50일선 위인지, 전날 마감 기준)
  상승장 → 사다리 10 → 30 → 60선 (한 번 올라간 단계 유지) · 비상 손절 4 ATR  (큰 추세를 끝까지)
  하락장 → 손절 3 ATR · +2 ATR 오르면 1/3 이익 실현 & 손절을 산 값(본전)으로 · 나머지는 사다리  (자주 이기기)
  최대 240봉 보유 (1시간봉 10일 · 4시간봉 40일) · 산 봉 안에서도 손절·이익 실현 확인 (시험과 같게)
"""

from __future__ import annotations

import time
from typing import Any, Callable

import httpx
import numpy as np
import pandas as pd

from futures_engine.engine import KST_OFFSET, major_down_line

COINS: list[dict] = []   # ① 1시간봉 노란 선 — 2026-12-23 체인링크 알림에서 뺌 (효과 약함: 2019~22 +32% · 2023~26 +41%). 다시 쓰려면 여기에 추가
MA_COINS = [dict(symbol="BTCUSDT", code="BTC", name="비트코인", icon="₿", decimals=1),                      # ② 4시간봉 정배열
            dict(symbol="XRPUSDT", code="XRP", name="리플", icon="✕", decimals=4)]
LADDER = (10, 30, 60)
COST = 0.001                         # 현물 수수료 한쪽 0.1%로 보수적으로 기록
UP_STOP, DN_STOP, DN_TP, DN_PART = 4.0, 3.0, 2.0, 1 / 3
MAX_HOLD = 240
EXIT_TXT = ("BTC 일봉 50일선 위(상승장)면 사다리 10→30→60선 매도·손절 4 ATR / 아래(하락장)면 +2 ATR에서 1/3 이익 실현 후 본전 손절·나머지 사다리·처음 손절 3 ATR")
RULE = "1시간봉: 고점 3번+ 닿은 노란 하락선 위로 종가 마감 + 200선 위 + MACD 0선 위·시그널 위 → 다음 봉 시가 매수 · " + EXIT_TXT
MA_RULE = ("4시간봉: 이동평균 5>60>40 → 5>40>60 정배열(40선이 60선 위로) + 200선 위 + MACD 0선 위·시그널 위 → 다음 봉 시가 매수 · " + EXIT_TXT +
           " · 최대 40일 (2019~2022 검증: 비트코인 +814% · 리플 +224%)")
API = "https://data-api.binance.vision/api/v3/klines"


def fetch(symbol: str, interval: str = "1h", bars: int = 2000) -> pd.DataFrame:
    rows, end = [], None
    while len(rows) < bars:
        params = dict(symbol=symbol, interval=interval, limit=1000)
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


def fetch_1h(symbol: str, bars: int = 2000) -> pd.DataFrame:
    return fetch(symbol, "1h", bars)


def btc_up_on(ts: np.ndarray) -> np.ndarray:
    """각 봉 시점에 '전날까지 끝난' BTC 일봉 종가가 50일선 위였는지 (UTC 날짜 기준)."""
    r = httpx.get(API, params=dict(symbol="BTCUSDT", interval="1d", limit=600), timeout=20)
    r.raise_for_status()
    k = r.json()
    day = pd.Series([float(x[4]) for x in k], index=[int(x[0]) // 1000 // 86400 for x in k])
    up = (day > day.rolling(50).mean()).shift(1)
    return pd.Series(ts // 86400).map(up).fillna(False).to_numpy(bool)


def _base(raw: pd.DataFrame):
    d = raw[raw["complete"]].reset_index(drop=True)
    o, h, l, c = (d[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    pc = np.r_[np.nan, c[:-1]]
    tr = np.fmax(np.fmax(h - l, np.abs(h - pc)), np.abs(l - pc))
    atr = pd.Series(tr).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean().to_numpy()
    ts = d["ts_utc"].to_numpy(np.int64)
    cs = pd.Series(c)
    ma200 = cs.rolling(200, min_periods=200).mean().to_numpy()
    macd = (cs.ewm(span=12, adjust=False).mean() - cs.ewm(span=26, adjust=False).mean()).to_numpy()
    sig9 = pd.Series(macd).ewm(span=9, adjust=False).mean().to_numpy()
    return d, o, h, l, c, pc, atr, ts, cs, ma200, macd, sig9


def _trade(cn: dict, raw: pd.DataFrame, o, h, l, c, pc, atr, ts, cs, buy: np.ndarray, up: np.ndarray, buy_text: Callable[[int, str], str],
           prefix: str, strategy: str, start: int, bar_h: int, idle_state: Callable[[int], dict], rule: str,
           star: np.ndarray | None = None) -> dict[str, Any]:
    """공통 매매: 다음 봉 시가 매수 → 장세에 따라 사다리(손4) 또는 1/3 이익 실현+본전(손3) → 사다리 · 최대 240봉."""
    kst = pd.to_datetime(ts + KST_OFFSET, unit="s").strftime("%m-%d %H:%M").tolist()
    lines = [cs.rolling(w, min_periods=w).mean().to_numpy() for w in LADDER]
    dec = cn["decimals"]
    events, trades = [], []

    def ev(i, kind, text, price, **kw):
        events.append(dict(ts=int(ts[i]), bar_kst=kst[i], kind=prefix + kind, text=text, price=round(float(price), dec), strategy=strategy, **kw))

    pos, pend_buy, pend_sell, was_near = None, None, False, False
    for i in range(start, len(c)):
        if pos is None:
            if pend_buy is not None:
                a, bull = atr[pend_buy], bool(up[pend_buy])
                pos = dict(entry=o[i], ei=i, entry_ts=int(ts[i]), stop=o[i] - (UP_STOP if bull else DN_STOP) * a, risk=1.5 * a, stage=0,
                           bull=bull, tp=None if bull else o[i] + DN_TP * a, left=1.0, parts=[],
                           star=bool(star[pend_buy]) if star is not None else False)
                pend_buy, was_near = None, False          # 산 봉 안에서도 손절·이익 실현을 바로 확인 (시험과 같게)
            elif buy[i] and np.isfinite(atr[i]):
                pend_buy = i
                bull = bool(up[i])
                plan = (f"상승장(BTC 일봉 50일선 위) → 사다리 10→30→60선 매도 · 비상 손절 {c[i] - UP_STOP * atr[i]:,.{dec}f}" if bull else
                        f"하락장(BTC 일봉 50일선 아래) → +2 ATR({c[i] + DN_TP * atr[i]:,.{dec}f})에서 1/3 이익 실현 후 손절을 산 값으로 · 나머지 사다리 · 처음 손절 {c[i] - DN_STOP * atr[i]:,.{dec}f}")
                st_ = bool(star[i]) if star is not None else False
                ev(i, "BUY", ("⭐ 60선 상승 전환 · " if st_ else "") + buy_text(i, plan), c[i], star=st_)
                continue
            else:
                continue
        p = pos
        if pend_sell:
            p["parts"].append((p["left"], o[i])); p["left"] = 0; p["xi"] = i
            pend_sell = False
        elif (i > p["ei"] and o[i] <= p["stop"]) or l[i] <= p["stop"]:
            px = o[i] if (i > p["ei"] and o[i] <= p["stop"]) else p["stop"]
            be = p["stop"] >= p["entry"]
            p["parts"].append((p["left"], px)); p["left"] = 0; p["xi"] = i
            ev(i, "STOP", (f"본전 손절선({p['stop']:,.{dec}f}) 도달 → 나머지 정리 (1/3은 이미 이익 실현)" if be else f"비상 손절선({p['stop']:,.{dec}f}) 도달 → 정리"), px)
        else:
            if p["tp"] is not None and h[i] >= p["tp"]:
                px = max(o[i], p["tp"]) if i > p["ei"] else p["tp"]
                p["parts"].append((DN_PART, px)); p["left"] -= DN_PART; p["tp"] = None; p["stop"] = max(p["stop"], p["entry"])
                ev(i, "PART", f"+2 ATR({px:,.{dec}f}) 도달 → 1/3 이익 실현 · 손절을 산 값({p['entry']:,.{dec}f})으로 올림 · 나머지는 사다리로", px)
            st = 0
            while st + 1 < len(lines) and lines[st][i] >= lines[st + 1][i]:
                st += 1
            p["stage"] = max(p["stage"], st)
            ln = lines[p["stage"]][i]
            rest = " (남은 2/3)" if p["left"] < 1 else ""
            if np.isfinite(ln) and c[i] < ln:
                pend_sell = True
                ev(i, "SELL", f"종가가 사다리 매도선({LADDER[p['stage']]}선 {ln:,.{dec}f}) 아래 → 다음 봉 시가 매도" + rest, c[i])
            elif i - p["ei"] + 1 >= MAX_HOLD:
                pend_sell = True
                ev(i, "SELL", f"보유 {MAX_HOLD * bar_h // 24}일 끝 → 다음 봉 시가 매도" + rest, c[i])
            else:
                nr = np.isfinite(ln) and (c[i] - ln) / atr[i] <= 0.3 and c[i] < pc[i]
                if nr and not was_near:
                    ev(i, "SELL_NEAR", f"가격이 사다리 매도선({LADDER[p['stage']]}선 {ln:,.{dec}f}) 바로 위까지 내려옴 → 아래로 마감하면 매도", c[i])
                was_near = bool(nr)
        if p["left"] <= 1e-9:
            ret = sum(w * (px / p["entry"] - 1) for w, px in p["parts"]) - 2 * COST
            trades.append(dict(entry_ts=p["entry_ts"], exit_ts=int(ts[p["xi"]]), entry=p["entry"], ret_pct=ret * 100,
                               r=ret * p["entry"] / p["risk"], mode="상승장" if p["bull"] else "하락장", star=p["star"]))
            pos = None
    last = len(c) - 1
    price = float(raw["close"].iat[-1])
    if pos is not None:
        ln = lines[pos["stage"]][last]
        state = dict(status="보유", entry=round(pos["entry"], dec), entry_kst=kst[pos["ei"]], stop=round(pos["stop"], dec),
                     stage=f"{LADDER[pos['stage']]}선 ({pos['stage'] + 1}단계)" + ("" if pos["bull"] else (" · 1/3 이익 실현함" if pos["left"] < 1 else " · 하락장 방식")),
                     line=round(float(ln), dec) if np.isfinite(ln) else None,
                     pnl_pct=round((price / pos["entry"] - 1) * 100, 2), pending=pend_sell, star=pos["star"])
    elif pend_buy is not None:
        state = dict(status="매수 신호", note="다음 봉 시가 매수 예정", ref=round(c[pend_buy], dec))
    else:
        state = dict(status="없음", btc_up=bool(up[last]), **idle_state(last))
    rr = np.array([t["r"] for t in trades])
    bt = dict(n=len(rr), win=round(float((rr > 0).mean() * 100), 1) if len(rr) else None, avg_r=round(float(rr.mean()), 2) if len(rr) else None,
              ret_sum=round(float(sum(t["ret_pct"] for t in trades)), 1),
              star_n=sum(1 for t in trades if t["star"]), star_ret_sum=round(float(sum(t["ret_pct"] for t in trades if t["star"])), 1),
              since=pd.to_datetime(ts[start] + KST_OFFSET, unit="s").strftime("%Y-%m-%d") if len(ts) > start else None)
    return dict(symbol=cn["symbol"], code=cn["code"], name=cn["name"], icon=cn["icon"], micro="현물", price=round(price, dec),
                time_kst=kst[last], state=state, backtest=bt, recent_events=events[-10:][::-1], rule=rule, _events=events, _trades=trades)


def analyze_coin(cn: dict, btc_up=None) -> dict[str, Any]:
    """① 1시간봉 노란 선."""
    raw = fetch(cn["symbol"], "1h", 2000)
    d, o, h, l, c, pc, atr, ts, cs, ma200, macd, sig9 = _base(raw)
    dv, dt, da, _ = major_down_line(h, c, atr)
    up = btc_up_on(ts) if btc_up is None else btc_up(ts)
    dec = cn["decimals"]
    kst = pd.to_datetime(ts + KST_OFFSET, unit="s").strftime("%m-%d %H:%M").tolist()
    with np.errstate(invalid="ignore"):
        brk = (c > dv) & (pc <= np.r_[np.nan, dv[:-1]]) & (dt >= 3)
        buy = np.nan_to_num((brk & (c > ma200) & (macd > 0) & (macd > sig9)).astype(float)).astype(bool)

    def txt(i, plan):
        a_ = da[i]
        return (f"노란 하락선({dv[i]:,.{dec}f} · {kst[a_]} 꼭지 {h[a_]:,.{dec}f}에서 시작 · 고점 {dt[i]}번 닿음) 위로 1시간봉 마감 + 200선 위 + MACD 0선·시그널 위 "
                f"→ 다음 봉 시가 매수 · {plan}")

    def idle(i):
        return dict(line=round(float(dv[i]), dec) if np.isfinite(dv[i]) else None, touches=int(dt[i]),
                    dist_pct=round((c[i] / dv[i] - 1) * 100, 2) if np.isfinite(dv[i]) else None,
                    above200=bool(c[i] > ma200[i]), macd_ok=bool(macd[i] > 0 and macd[i] > sig9[i]))

    return _trade(cn, raw, o, h, l, c, pc, atr, ts, cs, buy, up, txt, "C_", "코인추세선", 500, 1, idle, RULE)


def analyze_ma(cn: dict, btc_up=None, bars: int = 2000) -> dict[str, Any]:
    """② 4시간봉 정배열 (5>60>40 → 5>40>60)."""
    raw = fetch(cn["symbol"], "4h", bars)
    d, o, h, l, c, pc, atr, ts, cs, ma200, macd, sig9 = _base(raw)
    m5, m40, m60 = (cs.rolling(w, min_periods=w).mean().to_numpy() for w in (5, 40, 60))
    up = btc_up_on(ts) if btc_up is None else btc_up(ts)
    dec = cn["decimals"]
    with np.errstate(invalid="ignore"):
        ready = (m5 > m60) & (m60 > m40)
        aligned = (m5 > m40) & (m40 > m60)
        ev = aligned & np.r_[False, ready[:-1]]
        buy = np.nan_to_num((ev & (c > ma200) & (macd > 0) & (macd > sig9)).astype(float)).astype(bool)
        s60 = (m60 / np.r_[np.full(5, np.nan), m60[:-5]] - 1) * 100
        neg = pd.Series(np.nan_to_num((s60 < 0).astype(float))).rolling(21, min_periods=1).max().to_numpy() > 0
        star = np.nan_to_num((s60 > 0).astype(float)).astype(bool) & neg      # ⭐ 60선이 최근 20봉 안에 −에서 +로 (막 오르기 시작)

    def txt(i, plan):
        return (f"4시간봉 이동평균 5>60>40 → 40선이 60선 위로 (5>40>60 정배열 · 40선 {m40[i]:,.{dec}f} · 60선 {m60[i]:,.{dec}f}) + 200선 위 + MACD 0선·시그널 위 "
                f"→ 다음 봉 시가 매수 · {plan}")

    def idle(i):
        st = "준비(5>60>40) — 40선이 60선 위로 가면 신호" if ready[i] else ("정배열(5>40>60) 진행 중" if aligned[i] else "정배열 아님")
        return dict(note=st, above200=bool(c[i] > ma200[i]), macd_ok=bool(macd[i] > 0 and macd[i] > sig9[i]))

    return _trade(cn, raw, o, h, l, c, pc, atr, ts, cs, buy, up, txt, "G_", "코인정배열", 300, 4, idle, MA_RULE, star=star)


def _scan(coins, fn) -> list[dict]:
    out = []
    for cn in coins:
        try:
            out.append(fn(cn))
        except Exception as exc:  # noqa: BLE001
            out.append(dict(code=cn["code"], name=cn["name"], icon=cn["icon"], error=str(exc), _events=[], _trades=[]))
    return out


def scan() -> list[dict]:
    return _scan(COINS, analyze_coin)


def scan_ma() -> list[dict]:
    return _scan(MA_COINS, analyze_ma)
