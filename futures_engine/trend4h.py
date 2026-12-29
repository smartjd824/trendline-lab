"""🧭 금 + 코인 4시간봉 양방향 모의 기록 (실제 주문·신호 알림 없음).

규칙 (research_min_4hproof · 4hfinal · 4hlast)
- 4시간봉 종가 > 평균선 + 1 ATR 이면 롱, < 평균선 − 1 ATR 이면 숏, 반대 신호까지 유지. 평균선 30·60·120·300개를 똑같이 섞음
- 크기: 하루 위험 1% ÷ 최근 120봉 변동성, 최대 3배, 하루에 한 번만 바꿈
- 금 50% + 코인 50% (비트코인·이더리움·솔라나·리플·BNB 똑같이)
- 비용: 바꾼 금액의 절반 왕복 비용(왕복 금 1.5bp · 코인 20bp), 보유 비용 연 금 롱 3.7%·숏 −2%(받음) · 코인 롱 10%
시험(비용 뺌, 2021~26, 해마다 그때 상위 5개 코인): 연 12.3% · 가장 크게 준 때 −9.2% · 1년 손해 확률 11~14%(실력이 절반이면 28~30%)

기록: 끝난 봉만 사용, 신호 봉 다음 봉 시가에 바꿨다고 봄. 한 번 기록한 봉은 다시 계산하지 않음.
실행이 늦거나 빠져도 다음 실행 때 빠진 봉까지 이어서 계산. 손익은 처음 원금 대비 %를 더한 값(복리 아님).
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

KST = timezone(timedelta(hours=9))
SPEEDS = (30, 60, 120, 300)
H4 = 4 * 3600
ASSETS = {
    "GC": dict(name="금", icon="🥇", src="GC=F", w=.5, cost=1.5, long=.037, short=-.02, digits=1),
    "BTC": dict(name="비트코인", icon="₿", src="BTCUSDT", w=.1, cost=20., long=.10, short=0., digits=0),
    "ETH": dict(name="이더리움", icon="Ξ", src="ETHUSDT", w=.1, cost=20., long=.10, short=0., digits=1),
    "SOL": dict(name="솔라나", icon="◎", src="SOLUSDT", w=.1, cost=20., long=.10, short=0., digits=2),
    "XRP": dict(name="리플", icon="✕", src="XRPUSDT", w=.1, cost=20., long=.10, short=0., digits=4),
    "BNB": dict(name="BNB", icon="🔶", src="BNBUSDT", w=.1, cost=20., long=.10, short=0., digits=1),
}
MIN_BARS = 600


def hold(c: np.ndarray, m: np.ndarray, a: np.ndarray) -> np.ndarray:
    p, q = np.zeros(len(c)), 0.
    for i in range(len(c)):
        if c[i] > m[i] + a[i]:
            q = 1.
        elif c[i] < m[i] - a[i]:
            q = -1.
        p[i] = q
    return p


def positions(z: pd.DataFrame, day: np.ndarray) -> pd.DataFrame:
    """z(o,h,l,c): 끝난 4시간봉, 순서대로. 각 봉이 끝난 순간 아는 것만으로 정한 빠르기별 원금 배수(+롱 −숏)."""
    pc = z.c.shift()
    tr = np.maximum(z.h - z.l, np.maximum((z.h - pc).abs(), (z.l - pc).abs()))
    atr = tr.ewm(alpha=1 / 14).mean().to_numpy()
    sd = z.c.pct_change().rolling(120, min_periods=60).std().to_numpy() * 6 ** .5
    size = np.where(sd > 0, np.minimum(.01 / np.where(sd > 0, sd, 1), 3.), 0.)
    d = pd.Series(day)
    size = pd.Series(size).where(d != d.shift()).ffill().fillna(0).to_numpy()
    c = z.c.to_numpy()
    return pd.DataFrame({w: hold(c, z.c.rolling(w).mean().to_numpy(), atr) * size for w in SPEEDS}, index=z.index)


def bar_pnl(pos: pd.DataFrame, e: np.ndarray, end: np.ndarray, a: dict) -> np.ndarray:
    """i번째 값: e[i](신호 봉 다음 시가)에 맞춘 포지션을 e[i+1]까지 들고 있은 손익(비용 뺌). 마지막 봉은 아직 모름(nan)."""
    x = pos.to_numpy()
    r = np.r_[e[1:] / e[:-1] - 1, np.nan][:, None]
    yr = np.r_[np.diff(end), np.nan][:, None] / 86400 / 365
    turn = np.abs(np.diff(np.vstack([np.zeros(x.shape[1]), x]), axis=0)) * a["cost"] / 2e4
    return (x * r - turn - np.maximum(x, 0) * a["long"] * yr - np.maximum(-x, 0) * a["short"] * yr).mean(axis=1)


def load(code: str) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """(끝난 4시간봉 — index 봉 끝나는 시각(초), 다음 봉 시가, 하루 구분). 다음 봉이 아직 열리지 않은 마지막 봉은 뺌."""
    a = ASSETS[code]
    if code == "GC":
        import yfinance as yf
        h = yf.Ticker(a["src"]).history(period="720d", interval="1h", auto_adjust=False, actions=False).dropna(subset=["Close"])
        h.index = h.index.tz_convert("UTC")
        h = h[(h[["Open", "High", "Low", "Close"]] > 0).all(axis=1)]
        z = h.resample("4h", label="right", closed="left").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"}).dropna().set_axis(list("ohlc"), axis=1)
        hs, zs = h.index.as_unit("s").asi8, z.index.as_unit("s").asi8
        j = np.searchsorted(hs, zs)
        ok = j < len(hs)
        z, j = z[ok], j[ok]
        e = h.Open.to_numpy()[j]
        day = (z.index.tz_convert("America/New_York") + pd.Timedelta(hours=7)).strftime("%Y-%m-%d").to_numpy()
        return z.set_axis(zs[ok]), e, day
    from futures_engine.coin_engine import fetch
    d = fetch(a["src"], "4h", 3000)
    z = d[["open", "high", "low", "close"]].set_axis(list("ohlc"), axis=1).set_axis(d.ts_utc.to_numpy() + H4)
    e = np.r_[d.open.to_numpy()[1:], np.nan]
    ok = np.isfinite(e) & d.complete.to_numpy()
    z, e = z[ok], e[ok]
    return z, e, pd.to_datetime(z.index, unit="s").strftime("%Y-%m-%d").to_numpy()


def step(book: dict, code: str, z: pd.DataFrame, e: np.ndarray, day: np.ndarray) -> None:
    """이 자산에서 지난번 이후 새로 끝난 구간의 손익을 장부에 더함. 처음이면 지금 포지션에서 출발(진입 비용만)."""
    a = ASSETS[code]
    if len(z) < MIN_BARS:
        raise ValueError(f"4시간봉이 {len(z)}개뿐")
    pos, end = positions(z, day), z.index.to_numpy()
    s = book["assets"].get(code)
    x = pos.to_numpy()
    if s is None:
        s = book["assets"][code] = dict(last=int(end[-1]), pnl=round(-float(np.abs(x[-1]).mean()) * a["cost"] / 2e4 * a["w"], 8), flips=0,
                                        start_kst=datetime.fromtimestamp(int(end[-1]), KST).strftime("%Y-%m-%d %H:%M"))
        add_day(book, int(end[-1]), s["pnl"])
    else:
        if int(end[0]) > s["last"]:
            raise ValueError("시세가 지난 기록까지 이어지지 않음")
        # 저장된 가격·포지션부터 이어 붙임: 야후가 지난 봉 값을 나중에 고쳐도 이미 기록한 손익과 어긋나지 않음
        new = np.flatnonzero(end > s["last"])
        if len(new):
            px = np.r_[s["open"], e[new]]
            q = pd.DataFrame(np.vstack([[s["pos"][str(w)] for w in SPEEDS], x[new]]), columns=list(SPEEDS))
            ends = np.r_[s["last"], end[new]]
            y = bar_pnl(q, px, ends, a)[:-1]
            first_cost = np.abs(q.to_numpy()[0]).mean() * a["cost"] / 2e4              # 첫 줄 포지션 비용은 이미 뺐음
            y[0] += first_cost
            y[-1] -= np.abs(np.diff(q.to_numpy()[-2:], axis=0)).mean() * a["cost"] / 2e4   # 마지막 봉에서 바꾼 비용
            for t, v in zip(ends[1:], y * a["w"]):
                add_day(book, int(t), float(v))
            s["pnl"] = round(s["pnl"] + float(y.sum()) * a["w"], 8)
            s["flips"] += int((np.diff(np.sign(q.to_numpy()), axis=0) != 0).sum())
            s["last"] = int(end[-1])
        else:
            return
    s["open"] = float(e[-1])
    s["price"] = float(e[-1])
    s["pos"] = {str(w): float(v) for w, v in zip(SPEEDS, x[-1])}


def add_day(book: dict, ts: int, v: float) -> None:
    d = datetime.fromtimestamp(ts, KST).strftime("%Y-%m-%d")
    book["days"][d] = round(book["days"].get(d, 0.) + v, 8)


def update(state: dict, loader=load) -> list[str]:
    """모든 자산을 이어서 기록. 한 자산의 시세가 실패하면 그 자산만 건너뛰고 다음 실행에서 따라잡음."""
    book = state.setdefault("paper_trend4h", dict(assets={}, days={}))
    errors = []
    for code, a in ASSETS.items():
        try:
            step(book, code, *loader(code))
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{a['name']}(4시간봉 양방향): {str(exc)[:80]}")
    return errors


def summary(state: dict) -> dict | None:
    book = state.get("paper_trend4h")
    if not book or not book["assets"]:
        return None
    days = dict(sorted(book["days"].items()))
    cum = np.cumsum(list(days.values()))
    peak = np.maximum.accumulate(np.r_[0., cum])[1:]
    rows = []
    for code, a in ASSETS.items():
        s = book["assets"].get(code)
        if not s:
            continue
        v = [s["pos"][str(w)] for w in SPEEDS]
        rows.append(dict(code=code, name=a["name"], icon=a["icon"], price=round(s["price"], a["digits"]), up=sum(x > 0 for x in v), down=sum(x < 0 for x in v),
                         size_pct=round(float(np.mean(v)) * a["w"] * 100, 1), pnl_pct=round(s["pnl"] * 100, 2), flips=s["flips"],
                         last_kst=datetime.fromtimestamp(s["last"], KST).strftime("%m-%d %H:%M")))
    week = (datetime.now(KST) - timedelta(days=7)).strftime("%Y-%m-%d")
    return dict(since=min(s["start_kst"] for s in book["assets"].values()), total_pct=round(float(cum[-1]) * 100, 2), dd_pct=round(float((cum - peak).min()) * 100, 2),
                week_pct=round(sum(v for d, v in days.items() if d > week) * 100, 2), assets=rows, days=[[d, round(v * 100, 3)] for d, v in list(days.items())[-120:]])
