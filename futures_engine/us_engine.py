"""🇺🇸 미국 일봉 알림 — 지수 ETF 200일선 ±3% · 대표 12종목 큰 양봉 (야후 시세, 미국 장 마감 뒤 하루 한 번).

지수(S&P 500 · 나스닥100): 종가가 200일선 +3% 위 → 다음 날 사기 · 200일선 -3% 아래 → 다음 날 팔기 (사이에서는 그대로)
  근거(research_usetf2, 배당·쉬는 동안 이자 포함): S&P 500 2000~ 1년 8.7% / 최대 낙폭 -21% (보유 8.1% / -56%)
  2010년 이후처럼 계속 오르는 장에서는 그냥 보유가 더 벌었음 → 수익보다 폭락 피하기용
큰 양봉: 하루 상승률 > 전날까지 평소 하루 움직임(ATR14)의 2.5배 & 거래량 > 직전 50일 평균 1.5배 & 최근 60일 수익 > QQQ
  → 다음 날 시가 매수, 60거래일 뒤 매도. 앞 10거래일 안에 같은 조건이 있었으면 새 신호로 보지 않음
  근거(research_ussurge2, 2016~, 왕복 0.3%): 그 당시 거래대금 상위 30종목 215번 승률 66% 평균 +6.6% · 대표 12종목 243번 승률 68% 평균 +11.7%(아무 날 +8.1%)
"""

from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

INDEX = {"^GSPC": "S&P 500", "^NDX": "나스닥100"}
STOCKS = {"TSLA": "테슬라", "AAPL": "애플", "NVDA": "엔비디아", "AMZN": "아마존", "META": "메타", "GOOGL": "구글", "MSFT": "마이크로소프트",
          "NFLX": "넷플릭스", "AMD": "AMD", "AVGO": "브로드컴", "PLTR": "팔란티어", "MU": "마이크론"}
BAND, MA_DAYS = .03, 200
ATR_X, VOL_X, GAP, HOLD = 2.5, 1.5, 10, 60


def fetch(symbols: list[str], period: str) -> dict[str, pd.DataFrame]:
    """종목별 배당·분할 반영 일봉(open high low close volume raw). 아직 안 끝난 오늘 봉과 종가가 빈 봉은 뺌."""
    import yfinance as yf
    x = yf.download(symbols, period=period, interval="1d", group_by="ticker", auto_adjust=False, progress=False, threads=True)
    now = datetime.now(ZoneInfo("America/New_York"))
    out = {}
    for s in symbols:
        if s not in x.columns.get_level_values(0):
            continue
        d = x[s].dropna(subset=["Open", "High", "Low", "Close"])
        d.index = d.index.strftime("%Y-%m-%d")
        if (now.hour, now.minute) < (16, 20):
            d = d[d.index < now.strftime("%Y-%m-%d")]
        if len(d):
            f = d["Adj Close"] / d["Close"]
            out[s] = pd.DataFrame({k.lower(): d[k] * f for k in ("Open", "High", "Low", "Close")}).assign(volume=d["Volume"], raw=d["Close"])
    return out


def index_table(close: pd.Series) -> pd.DataFrame:
    """날짜별 close · ma · on(보유 상태)."""
    ma = close.rolling(MA_DAYS).mean()
    up, down = close > ma * (1 + BAND), close < ma * (1 - BAND)
    on = pd.Series(np.where(up, 1., np.where(down, 0., np.nan)), close.index).ffill().fillna(0).astype(bool)
    return pd.DataFrame({"close": close, "ma": ma, "on": on})


def surge(d: pd.DataFrame, qqq: pd.Series) -> pd.DataFrame:
    """날짜별 ret · atr_x(평소의 몇 배) · vol_x · signal."""
    c, pc = d["close"], d["close"].shift()
    high, low = d[["high", "close"]].max(axis=1), d[["low", "close"]].min(axis=1)
    tr = np.fmax(high - low, np.fmax((high - pc).abs(), (low - pc).abs()))
    atr = tr.ewm(alpha=1 / 14, min_periods=14).mean() / c
    q = qqq.reindex(c.index).ffill()
    o = pd.DataFrame({"ret": c / pc - 1})
    o["atr_x"] = o.ret / atr.shift()
    o["vol_x"] = d["volume"] / d["volume"].rolling(50).mean().shift()
    raw = (o.atr_x > ATR_X) & (o.vol_x > VOL_X) & (c / c.shift(60) > q / q.shift(60)) & c.shift(250).notna()
    o["signal"] = raw & ~(raw.shift(1, fill_value=False).rolling(GAP, min_periods=1).max() > 0)
    return o
