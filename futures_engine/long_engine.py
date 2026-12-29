"""🟢🔥 장기 상승 올라타기 (일봉) — 코스피 매수 알림 · 👀 코스닥 지켜볼 종목 · 하루 한 번(장 마감 뒤 완성된 일봉).

후보: 최근 60일 거래대금(가운데값) 코스피 1~300위 · 코스닥 1~700위, 상장 260일+, 최근 260일 안에 하루 ±31% 넘는 가격 점프 없음
① 🟢 안정형: 종가가 지난 250일 최고가 위 + 하루 움직임(ATR14/종가) < 3% + 최근 60일 중 50일 이상 60일선 위
② 🔥 대박형: 종가가 지난 500일 최고가 위 + 하루 움직임 ≥ 3% + 최근 60일 동안 하루 +10% 넘는 급등 없음
   코스닥은 평소 움직임이 커서 3% → 4.2%, 10% → 14% (research_long_world)
같은 종목은 앞 120거래일 안에 ①·② 신호가 없었을 때만 → 다음 날 시가 매수
매도(코스피): 종가가 상승 추세선(앞뒤 20일 저점 두 개를 이은 선)과 120일선보다 모두 아래 → 다음 날 시가
      추세선이 없으면 120일선만 (안 그러면 저점이 계속 낮아지는 종목을 -80%까지 못 판 사례가 있었음)
근거(research_long_world, 왕복 비용 0.5% 뺀 값, 2020~2026): ① 승률 46% 거래당 +12% · ② 승률 40% 거래당 +12% (절반 넘게 손해)
      코스닥 2023~ 승률 38% 거래당 +9% → 매수 추천이 아니라 지켜볼 종목. 상장폐지 종목이 자료에 없어 실제는 이보다 낮을 수 있음
③ 📉 과매도 우량주 (코스피 거래대금 1~100위만, research_pdf_mr · mr2):
   종가가 20일선 −2×표준편차(볼린저 하단) 아래 + 20일선보다 15% 넘게 아래 + RSI14 < 30, 같은 종목은 앞 신호에서 5거래일 지나야 → 다음 날 시가 매수
   매도: 종가가 20일선 위로 회복하거나 산 날부터 20거래일째 마감 → 다음 날 시가. 손절 없음
   근거(다음 날 시가 매수, 왕복 비용 0.5% 뺌): 2020~2026 444번 승률 66% 거래당 +5.2%, 가장 나쁜 거래 −40% (2005~ −57%)
   장기 상승 신호 14칸 + 과매도 6칸으로 나눈 계좌가 장기 상승만 20칸보다 나았음 (연 18.0%/낙폭 −39% vs 16.6%/−46%)
200일선 상태(알림에 표시만, 신호를 거르지는 않음): 20일 동안 200일선이 1% 넘게 오름=상승 · 1% 넘게 내림=하락 · 그 사이=평평 (research_recheck, 2005~2026)
종목 목록: krx_list.csv (새로 상장한 종목은 목록을 다시 만들어야 들어옴)
"""

from __future__ import annotations

import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

KST = timezone(timedelta(hours=9))
LIST = Path(__file__).with_name("krx_list.csv")
MARKETS = {"KOSPI": dict(suffix=".KS", top=300, atr=.03, jump=.10), "KOSDAQ": dict(suffix=".KQ", top=700, atr=.042, jump=.14)}
GAP, PIVOT = 120, 20
DIP_TOP, DIP_DROP, DIP_RSI, DIP_GAP, DIP_HOLD = 100, .15, 30, 5, 20
MIN_COVER = .85          # 시세를 이만큼 못 받으면 순위가 틀어지므로 계산하지 않음


def stock_list() -> pd.DataFrame:
    return pd.read_csv(LIST, dtype=str)


def fetch(symbols: list[str], period: str = "3y", chunk: int = 100) -> dict[str, pd.DataFrame]:
    """{open, high, low, close, adj, volume: 날짜×종목}. 못 받은 종목은 한 번 더 시도."""
    import yfinance as yf
    got: dict[str, pd.DataFrame] = {}
    for attempt in range(2):
        todo = [s for s in symbols if s not in got]
        for k in range(0, len(todo), chunk):
            part = todo[k:k + chunk]
            try:
                x = yf.download(part, period=period, interval="1d", group_by="ticker", auto_adjust=False, progress=False, threads=True)
            except Exception as exc:  # noqa: BLE001
                print("시세 받기 실패, 다시 시도:", str(exc)[:80])
                time.sleep(20)
                continue
            for s in part:
                if s in x.columns.get_level_values(0):
                    d = x[s].dropna(subset=["High"])
                    if len(d) >= 60:
                        got[s] = d.set_axis(d.index.strftime("%Y-%m-%d"))
            time.sleep(1)
        if attempt == 0 and len(got) < len(symbols):
            time.sleep(10)
    names = {"open": "Open", "high": "High", "low": "Low", "close": "Close", "adj": "Adj Close", "volume": "Volume"}
    return {k: pd.DataFrame({s: d[c] for s, d in got.items()}).sort_index() for k, c in names.items()}


def panel(raw: dict[str, pd.DataFrame], use_adj: bool) -> dict[str, pd.DataFrame]:
    """연구와 같은 손질: 배당 반영(코스피) · 고가/저가 바로잡기 · 가격제한폭 넘는 점프는 앞 가격을 맞춰 이어 붙임."""
    good = np.logical_and.reduce([(raw[k] > 0).to_numpy() for k in ("open", "high", "low", "close")])
    p = {k: raw[k].where(good) for k in ("open", "high", "low", "close")}
    val = p["close"] * raw["volume"].where(good)
    if use_adj:
        f = (raw["adj"] / raw["close"]).where(good)
        p = {k: v * f for k, v in p.items()}
    stack = np.stack([p[k].to_numpy() for k in ("open", "high", "low", "close")])
    p["high"], p["low"] = (pd.DataFrame(g(stack, axis=0), val.index, val.columns) for g in (np.max, np.min))
    n = p["close"].notna().sum(axis=1)
    ok = n > n.rolling(20, min_periods=1).median() * .5          # 휴장일·아직 덜 들어온 날 제외
    p = {k: v[ok] for k, v in p.items()}
    c = p["close"].ffill()
    r = c / c.shift()
    j = r.where((r > 1.31) | (r < .69), 1.).fillna(1.)
    back = j[::-1].cumprod()[::-1].shift(-1).fillna(1.)
    p = {k: v * back for k, v in p.items()}
    return p | {"val": val[ok], "jump": j != 1}


def drop_unfinished(raw: dict[str, pd.DataFrame], now: datetime | None = None) -> dict[str, pd.DataFrame]:
    """오늘 일봉은 15:40부터만 완성으로 봄."""
    now = now or datetime.now(KST)
    if (now.hour, now.minute) >= (15, 40):
        return raw
    today = now.strftime("%Y-%m-%d")
    return {k: v[v.index < today] for k, v in raw.items()}


def fill_last_close(raw: dict[str, pd.DataFrame], keep: set[str]) -> dict[str, pd.DataFrame]:
    """야후가 마지막 날 종가만 비워 줄 때: 1년 최고가를 넘었거나 크게 빠졌을 수 있는 종목과 keep(알림 보낸 종목)만 정규장 종가를 따로 받아 채움.
    나머지는 고가·저가로 보아 신호가 날 수 없으므로 고가·저가 가운데값으로 자리만 채움."""
    import yfinance as yf
    if raw["close"].empty:
        return raw
    raw = {k: v.copy() for k, v in raw.items()}
    day, h = raw["close"].index[-1], raw["high"]
    miss = raw["close"].loc[day].isna() & h.loc[day].notna()
    if not miss.any():
        return raw
    deep = raw["low"].loc[day] < raw["close"].iloc[:-1].tail(19).mean() * (1 - DIP_DROP + .02)      # 과매도 후보 (20일선이 조금 달라질 여유 포함)
    maybe = miss & ((h.loc[day] > h.iloc[:-1].tail(250).max()) | deep | h.columns.isin(list(keep)))
    fill = ((h.loc[day] + raw["low"].loc[day]) / 2).where(miss & ~maybe)
    for s in maybe.index[maybe]:
        try:
            m = yf.Ticker(s).history_metadata
            t = pd.Timestamp(m["regularMarketTime"], **({} if isinstance(m["regularMarketTime"], pd.Timestamp) else {"unit": "s", "tz": "UTC"})).tz_convert(KST)
            if t.strftime("%Y-%m-%d") == day:
                fill[s] = float(m["regularMarketPrice"])
        except Exception as exc:  # noqa: BLE001 — 못 받으면 비워 두고 다음 실행 때 다시 확인
            print("종가 확인 실패", s, str(exc)[:60])
    print(f"{day} 빈 종가 {int(miss.sum())}종목 · 따로 확인 {int(maybe.sum())} · 못 받음 {int(fill[maybe].isna().sum())}")
    for k in ("close", "adj"):
        raw[k].loc[day] = raw[k].loc[day].fillna(fill)
    return raw


def signals(p: dict[str, pd.DataFrame], mkt: str) -> dict[str, pd.DataFrame]:
    """날짜×종목 표: stable(①) · big(②) · event(새 신호) · atr(하루 움직임)."""
    m = MARKETS[mkt]
    c, h, l = p["close"], p["high"].fillna(p["close"]), p["low"].fillna(p["close"])
    ret = c.pct_change(fill_method=None)
    bad = (p["jump"] | (ret.abs() > .31)).rolling(260, min_periods=1).max() > 0
    old = c.shift(260).notna()
    amt = p["val"].rolling(60, min_periods=40).median().where(~bad)
    if mkt == "KOSPI":
        amt = amt.where(old)
    rank = amt.rank(axis=1, ascending=False)
    universe = (rank <= m["top"]) & old & c.notna()
    pc = c.shift()
    tr = np.fmax(h - l, np.fmax((h - pc).abs(), (l - pc).abs()))
    atr = tr.ewm(alpha=1 / 14, min_periods=14).mean() / c
    high = {w: c > h.rolling(w, min_periods=int(w * .98)).max().shift(1) for w in (250, 500)}
    steady = (c > c.rolling(60).mean()).rolling(60).sum() >= 50
    calm = (ret > m["jump"]).rolling(60).sum() == 0
    stable = universe & high[250] & (atr < m["atr"]) & steady
    big = universe & high[500] & (atr >= m["atr"]) & calm
    any_ = stable | big
    event = any_ & ~(any_.shift(1, fill_value=False).rolling(GAP, min_periods=1).max() > 0)
    return dict(stable=stable, big=big, event=event, atr=atr, universe=universe, rank=rank.where(~bad & old))


def dips(p: dict[str, pd.DataFrame], rank: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """③ 과매도 우량주. event(새 신호) · dev(20일선과의 차이) · rsi."""
    c = p["close"]
    r = c.pct_change(fill_method=None)
    up, dn = (x.ewm(alpha=1 / 14, min_periods=14).mean() for x in (r.clip(lower=0), -r.clip(upper=0)))
    rsi = 100 * up / (up + dn)
    f = c.ffill()
    ma, sd = f.rolling(20).mean(), f.rolling(20).std()
    hit = ((f < ma - 2 * sd) & (f < ma * (1 - DIP_DROP)) & (rsi < DIP_RSI) & (rank <= DIP_TOP) & c.notna()).to_numpy()
    event = np.zeros_like(hit)
    for j in np.flatnonzero(hit.any(axis=0)):
        last = -10 ** 9
        for i in np.flatnonzero(hit[:, j]):
            if i - last > DIP_GAP:
                event[i, j], last = True, i
    return dict(event=pd.DataFrame(event, c.index, c.columns), dev=f / ma - 1, rsi=rsi)


def trend200(p: dict[str, pd.DataFrame], sym: str, date: str) -> str | None:
    """그날 200일선 상태: up(상승) · flat(평평) · down(하락). 자료가 모자라면 None."""
    ma = p["close"][sym].ffill().rolling(200).mean()
    chg = (ma / ma.shift(20) - 1).get(date, np.nan) * 100
    return None if not np.isfinite(chg) else "up" if chg > 1 else "down" if chg < -1 else "flat"


def dip_exit(p: dict[str, pd.DataFrame], sym: str, date: str) -> tuple[str, str] | None:
    """date 신호로 다음 날 산 종목이 팔 때가 됐으면 (매도 신호 날, 이유)."""
    c = p["close"][sym].ffill()
    ma = c.rolling(20).mean()
    after = c.index[c.index > date][:DIP_HOLD]
    for k, d in enumerate(after, 1):
        if c[d] > ma[d]:
            return d, "20일선 회복"
        if k == DIP_HOLD:
            return d, "20거래일 지남"
    return None


def support_line(low: np.ndarray, k: int = PIVOT) -> np.ndarray:
    """확인된(앞뒤 k일) 저점 두 개를 이은 상승 추세선. 최근 두 저점이 내려가면 선 없음(nan)."""
    n = len(low)
    w = pd.Series(low).rolling(2 * k + 1, center=True).min().to_numpy()
    piv = np.flatnonzero(low == w)
    if len(piv):
        piv = piv[np.r_[True, np.diff(piv) > 1]]
    piv = piv[piv + k < n]
    v = np.full(n, np.nan)
    for i in range(1, len(piv)):
        a, b = piv[i - 1], piv[i]
        start, end = b + k + 1, (piv[i + 1] + k + 1 if i + 1 < len(piv) else n)
        if low[b] > low[a]:
            v[start:end] = low[a] + (low[b] - low[a]) * (np.arange(start, end) - a) / (b - a)
    return v


def sell_table(p: dict[str, pd.DataFrame], sym: str) -> pd.DataFrame:
    """한 종목의 매도 판단 표 (close, line, ma120, sell)."""
    c = p["close"][sym]
    first = c.first_valid_index()
    c = c.loc[first:].ffill()
    line = support_line(p["low"][sym].loc[first:].fillna(p["close"][sym].loc[first:]).ffill().to_numpy(float))
    d = pd.DataFrame({"close": c, "line": line, "ma120": c.rolling(120).mean()})
    d["sell"] = ~(d.close >= d.line) & (d.close < d.ma120)      # 추세선이 없으면(저점이 내려가는 중) 120일선만 봄
    return d
