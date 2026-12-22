"""🚀 코스닥 강한 돌파 (일봉) — 사이트 코스닥 종목 + 안랩 (야후 시세) · 하루 한 번(장 마감 뒤 완성된 일봉) 확인.

매수: 노란 하락선(고점 2번+ 닿음, 좌우 5일 · 최근 250일) 위로 종가 돌파 & 큰 흐름 상승(50일선 > 200일선) & 거래량 ≥ 직전 20일 평균 3배
      → 다음 날 시가
매도: 사다리 10 → 30 → 60일선 (한 번 올라간 단계 유지) 아래로 종가 마감 → 다음 날 시가 · 비상 손절 4 ATR · 최대 120일
근거 (research_kosdaq_rule · research_kosdaq_rule2, 코스닥 80종목 2020~): 342번 승률 34% · 1회 +11.8% (큰 거래 1% 빼도 +7.4%)
      2020~21 +6.5% · 2022~23 +13.7% · 2024~ +14.8% · 같은 규칙 코스피도 +6.5% (세 기간 모두 플러스) · 거래량 조건 없으면 +7.4%
🚀 안랩형 (참고, 큰 흐름 상관없이) — research_ahnlab_type · research_ahnlab_type2 · research_ahnlab_near:
  20일 최고가 돌파 & 전날 5·20·40일선 간격 ≤ 4%(모임) & 거래량 3배 & 고가 마감(종가가 그날 범위 위 1/4) & 1년 고점에서 30% 안
  → 1년 약 40번 · 승률 34% · 1회 +15.6% (큰 거래 1% 빼도 +10.4%) · 안랩 2026-09-15 신호 → +426%
  같은 날 노란 선(120일·250일, 2번+)도 넘으면 ⭐ · 산 뒤 노란 선을 넘으면 '⭐ 노란 선도 돌파' 확인 알림 (한 번)
비용: 한쪽 0.25%
"""

from __future__ import annotations

import time
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
import pandas as pd

from futures_engine.engine import KST_OFFSET, major_down_line

KST = timezone(timedelta(hours=9))
EXTRA = [("053800.KQ", "안랩")]
LADDER = (10, 30, 60)
STOP_ATR, VOL_X, MAX_HOLD, COST = 4.0, 3.0, 120, 0.0025
RULE = ("일봉: 고점 2번+ 닿은 노란 하락선 위로 종가 마감 + 큰 흐름 상승(50일선>200일선) + 거래량 20일 평균 3배 이상 → 다음 날 시가 매수 · "
        "사다리 10→30→60일선 매도 · 비상 손절 4 ATR (2020~ 코스닥 80종목: 1회 +11.8%, 승률 34%, 세 기간 모두 플러스)")


def symbols() -> list[tuple[str, str]]:
    from config import ASSETS
    out = [(a["symbol"], a["name"]) for a in ASSETS if a["market"] == "KOSDAQ"]
    return out + [x for x in EXTRA if x[0] not in {s for s, _ in out}]


def _flat(df: pd.DataFrame, sym: str) -> pd.DataFrame:
    if isinstance(df.columns, pd.MultiIndex):
        lv0 = df.columns.get_level_values(0)
        df = df[sym] if sym in lv0 else df.xs(sym, axis=1, level=1)
    return df.dropna(subset=["Open", "High", "Low", "Close"])


def completed(d: pd.DataFrame) -> pd.DataFrame:
    """오늘 일봉은 장 마감(15:30) 뒤 15:40부터만 완성으로 봄."""
    now = datetime.now(KST)
    if len(d) and d.index[-1].date() == now.date() and (now.hour, now.minute) < (15, 40):
        return d.iloc[:-1]
    return d


def analyze(sym: str, name: str, d: pd.DataFrame) -> dict[str, Any]:
    d = completed(d)
    o, h, l, c, v = (d[k].to_numpy(float) for k in ("Open", "High", "Low", "Close", "Volume"))
    idx = d.index.tz_localize(None) if d.index.tz is not None else d.index
    ts = (idx.as_unit("s").astype("int64").to_numpy() - 9 * 3600)          # 한국 날짜 0시 → UTC 초
    day = [x.strftime("%m-%d") + " 일봉" for x in idx]
    pc = np.r_[np.nan, c[:-1]]
    atr = pd.Series(np.fmax(np.fmax(h - l, np.abs(h - pc)), np.abs(l - pc))).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean().to_numpy()
    cs = pd.Series(c)
    m50, m200 = cs.rolling(50).mean().to_numpy(), cs.rolling(200).mean().to_numpy()
    lines = [cs.rolling(w).mean().to_numpy() for w in LADDER]
    with np.errstate(invalid="ignore", divide="ignore"):
        dv, dt, da, _ = major_down_line(h, c, atr, 5, 250)
        volr = v / pd.Series(v).rolling(20, min_periods=10).mean().shift(1).to_numpy()
        brk = np.nan_to_num(((c > dv) & (pc <= np.r_[np.nan, dv[:-1]]) & (dt >= 2)).astype(float)).astype(bool)
        reg = np.nan_to_num((m50 > m200).astype(float)).astype(bool)
        vok = np.nan_to_num(volr) >= VOL_X
    buy = brk & reg & vok
    hh = pd.Series(h).rolling(20).max().shift(1).to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        d1, t1, _, _ = major_down_line(h, c, atr, 3, 120)
        ybrk = (np.nan_to_num(((c > d1) & (pc <= np.r_[np.nan, d1[:-1]]) & (t1 >= 2)).astype(float)).astype(bool) | brk)
        m5, m20, m40 = (cs.rolling(w).mean().to_numpy() for w in (5, 20, 40))
        sp = (np.fmax(np.fmax(m5, m20), m40) - np.fmin(np.fmin(m5, m20), m40)) / c
        gather = np.nan_to_num((np.r_[np.nan, sp[:-1]] <= 0.04).astype(float)).astype(bool)
        hi1y = np.nan_to_num((c >= 0.7 * pd.Series(h).rolling(250, min_periods=120).max().to_numpy()).astype(float)).astype(bool)
        hclose = np.nan_to_num(((c - l) >= 0.75 * (h - l)).astype(float)).astype(bool)
        ahn = np.nan_to_num((c > hh).astype(float)).astype(bool) & gather & vok & hclose & hi1y
    events, trades = [], []

    def ev(i, kind, text, price, **kw):
        events.append(dict(ts=int(ts[i]), bar_kst=day[i], kind=kind, text=text, price=round(float(price)), daily=True, **kw))

    def run(sig, P, strategy, buy_text, confirm=None):
        tr = []
        pos, pend_buy, pend_sell, was_near = None, None, False, False
        for i in range(260, len(c)):
            if pos is None:
                if pend_buy is not None:
                    a = atr[pend_buy]
                    pos = dict(entry=o[i], ei=i, entry_ts=int(ts[i]), stop=o[i] - STOP_ATR * a, stage=0, confirmed=bool(confirm[pend_buy]) if confirm is not None else False)
                    pend_buy, was_near = None, False
                elif sig[i] and np.isfinite(atr[i]):
                    pend_buy = i
                    star = bool(confirm[i]) if confirm is not None else False
                    ev(i, P + "BUY", ("⭐ 노란 선도 돌파 · " if star else "") + buy_text(i), c[i], strategy=strategy, star=star)
                    continue
                else:
                    continue
            p = pos
            if pend_sell:
                p["exit"], p["xi"] = o[i], i
                pend_sell = False
            elif l[i] <= p["stop"]:
                px = min(o[i], p["stop"]) if i > p["ei"] else p["stop"]
                p["exit"], p["xi"] = px, i
                ev(i, P + "STOP", f"비상 손절선({p['stop']:,.0f}) 도달 → 정리", px, strategy=strategy)
            else:
                if confirm is not None and not p["confirmed"] and confirm[i]:
                    p["confirmed"] = True
                    ev(i, P + "CONFIRM", f"⭐ 노란 선도 돌파 ({c[i]:,.0f}) — 산 뒤 노란 하락선까지 넘음 → 더 확실한 상승 신호 (매도 규칙은 그대로)", c[i], strategy=strategy, star=True)
                st = 0
                while st + 1 < len(lines) and lines[st][i] >= lines[st + 1][i]:
                    st += 1
                p["stage"] = max(p["stage"], st)
                ln = lines[p["stage"]][i]
                if np.isfinite(ln) and c[i] < ln:
                    pend_sell = True
                    ev(i, P + "SELL", f"종가가 사다리 매도선({LADDER[p['stage']]}일선 {ln:,.0f}) 아래 → 다음 날 시가 매도", c[i], strategy=strategy)
                elif i - p["ei"] + 1 >= MAX_HOLD:
                    pend_sell = True
                    ev(i, P + "SELL", f"보유 {MAX_HOLD}일 끝 → 다음 날 시가 매도", c[i], strategy=strategy)
                else:
                    nr = np.isfinite(ln) and (c[i] - ln) / atr[i] <= 0.3 and c[i] < pc[i]
                    if nr and not was_near:
                        ev(i, P + "SELL_NEAR", f"가격이 사다리 매도선({LADDER[p['stage']]}일선 {ln:,.0f}) 바로 위까지 내려옴 → 아래로 마감하면 매도", c[i], strategy=strategy)
                    was_near = bool(nr)
            if "exit" in p:
                tr.append(dict(entry_ts=p["entry_ts"], exit_ts=int(ts[p["xi"]]), entry=p["entry"], exit=p["exit"],
                               ret_pct=(p["exit"] / p["entry"] - 1 - 2 * COST) * 100, star=p["confirmed"]))
                pos = None
        return tr, pos, pend_buy, pend_sell

    trades, pos, pend_buy, pend_sell = run(buy, "Q_", "코스닥돌파", lambda i: (
        f"노란 하락선({dv[i]:,.0f} · 고점 {dt[i]}번 닿음) 위로 종가 마감 + 큰 흐름 상승 + 거래량 {volr[i]:.1f}배 "
        f"→ 다음 날 시가 매수 (사다리 10→30→60일선 매도 · 비상 손절 {c[i] - STOP_ATR * atr[i]:,.0f})"))
    a_trades, a_pos, a_pend, _ = run(ahn, "H_", "안랩형", lambda i: (
        f"20일 최고가({hh[i]:,.0f}) 위로 고가 마감 + 이평선 모임(5·20·40 간격 {sp[i - 1] * 100:.1f}%) + 거래량 {volr[i]:.1f}배 · 1년 고점에서 30% 안 "
        f"(큰 흐름 {'상승' if reg[i] else '하락'}) → 다음 날 시가 매수 · 참고용 — 크게 터질 때가 있지만 3번 중 2번은 손절 (사다리 매도 · 비상 손절 {c[i] - STOP_ATR * atr[i]:,.0f})"), confirm=ybrk)
    last = len(c) - 1
    price = float(c[last])
    if pos is not None:
        ln = lines[pos["stage"]][last]
        state = dict(status="보유", entry=round(pos["entry"]), entry_kst=day[pos["ei"]], stop=round(pos["stop"]), stage=f"{LADDER[pos['stage']]}일선",
                     line=round(float(ln)) if np.isfinite(ln) else None, pnl_pct=round((price / pos["entry"] - 1) * 100, 2), pending=pend_sell)
    elif pend_buy is not None:
        state = dict(status="매수 신호", note="다음 날 시가 매수 예정", ref=round(c[pend_buy]))
    else:
        state = dict(status="없음", regime_up=bool(reg[last]), touches=int(dt[last]), vol_x=round(float(volr[last]), 1) if np.isfinite(volr[last]) else None,
                     line=round(float(dv[last])) if np.isfinite(dv[last]) else None,
                     dist_pct=round((c[last] / dv[last] - 1) * 100, 2) if np.isfinite(dv[last]) else None)
    if a_pos is not None:
        a_state = dict(status="보유", entry=round(a_pos["entry"]), entry_kst=day[a_pos["ei"]], pnl_pct=round((price / a_pos["entry"] - 1) * 100, 2), star=a_pos["confirmed"])
    elif a_pend is not None:
        a_state = dict(status="매수 신호", note="다음 날 시가 매수 예정")
    else:
        a_state = dict(status="없음")
    one_year = ts[last] - 365 * 86400
    ra = np.array([t["ret_pct"] for t in a_trades if t["entry_ts"] >= one_year])
    rr = np.array([t["ret_pct"] for t in trades if t["entry_ts"] >= one_year])
    bt = dict(n=len(rr), win=int((rr > 0).sum()), ret_sum=round(float(rr.sum()), 1),
              ahn_n=len(ra), ahn_win=int((ra > 0).sum()), ahn_ret_sum=round(float(ra.sum()), 1))
    return dict(symbol=sym, code=sym.replace(".KQ", ""), name=name, market="KOSDAQ", icon="🚀", micro="주식", price=round(price),
                time_kst=day[last], state=state, ahn_state=a_state, backtest=bt, recent_events=sorted(events, key=lambda e: e["ts"])[-5:][::-1],
                _events=events, _trades=trades, _ahn_trades=a_trades)


def scan() -> list[dict]:
    import yfinance as yf
    syms = symbols()
    D = yf.download([s for s, _ in syms], period="2y", interval="1d", group_by="ticker", auto_adjust=True, progress=False, threads=True)
    out = []
    for s, nm in syms:
        try:
            d = _flat(D, s)
            if len(d) < 300:
                raise ValueError("시세 부족")
            out.append(analyze(s, nm, d))
        except Exception as exc:  # noqa: BLE001
            out.append(dict(symbol=s, code=s.replace(".KQ", ""), name=nm, market="KOSDAQ", icon="🚀", error=str(exc), _events=[], _trades=[]))
    return out
