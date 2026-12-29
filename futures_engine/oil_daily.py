"""🛢 원유 일봉 — 매수(정식 알림) · 매도(⚠️ 참고 알림)와 모의 기록.

가격은 원유 ETF(USO) 일봉 종가: 월물 교체가 반영돼 있어 실제 투자 수익과 맞음 (야후 CL=F는 교체 때 가격이 튀어 200일선이 어긋남)
규칙 (research_oil_daily · turn · sell_len, 1985~2026년 월물을 반영한 원유 선물)
- 매수: 10일선이 40일선 위로 + 200일선이 1달(21일)·2달(42일) 전보다 높음, 또는 1달 -2%까지 내려도 1달 전보다 기울기가 좋아지는 중 → 60거래일 보유
  54번 승률 70% · 1번당 +9.1% (~1999 +12.0 · 2000~12 +9.9 · 2013~ +6.3) · 가장 나쁜 거래 -20%
- 매도: 20일선이 120일선 아래로 + 200일선이 1달·2달 전보다 낮고 2달 변화 5.33% 이내 → 종가가 120일선 위면 정리
  13번 승률 54% · 1번당 +12.4%, 번 것은 거의 폭락 5번. 다른 선물에서는 안 통하고, USO로 계산하면 2014년 폭락 신호가 없음 → 참고만
- 신호는 끝난 일봉 종가, 들어가기·나오기는 다음 거래일 종가로 기록. 비용 한쪽 5bp + 월물 교체 21일에 3bp. 손절 없음
알림은 보내는 데 성공할 때까지 outbox에 남음. 실행이 빠져도 빠진 날부터 이어서 처리.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from signfmt import mark, pct

KST = timezone(timedelta(hours=9))
KEY, SYMBOL = "paper_oil_daily", "USO"
HOLD, TURN, GENTLE = 60, .02, .0533
NEED = 250                       # 200일선과 42일 전 비교에 필요한 최소 봉 수


def lines(c: np.ndarray) -> dict[str, np.ndarray]:
    s = pd.Series(c, dtype=float)
    m = {w: s.rolling(w).mean() for w in (10, 20, 40, 120, 200)}
    a, b = m[200] / m[200].shift(21) - 1, m[200] / m[200].shift(42) - 1
    rise = ((a > 0) & (b > 0)) | ((a < 0) & (a >= -TURN) & (a - a.shift(21) > 0))
    fall = (a < 0) & (b < 0) & (b.abs() <= GENTLE)
    d1, d2 = m[10] - m[40], m[20] - m[120]
    return dict(buy=((d1 > 0) & (d1.shift() <= 0) & rise).to_numpy(), sell=((d2 < 0) & (d2.shift() >= 0) & fall).to_numpy(), m120=m[120].to_numpy(),
                a=a.to_numpy(), b=b.to_numpy(), gap=(m[10] / m[40] - 1).to_numpy(), gap2=(m[20] / m[120] - 1).to_numpy(), rise=rise.to_numpy(), fall=fall.to_numpy())


def ret_of(side: int, entry: float, px: float, bars: int) -> float:
    return side * (px / entry - 1) - 1e-3 - bars * 3e-4 / 21


def step(book: dict, days: list[str], close: list[float]) -> None:
    """days·close: 끝난 일봉만, 오래된 것부터."""
    if len(days) < NEED:
        return
    c, L = np.asarray(close, float), lines(close)
    if "last" not in book:                      # 처음이면 지난 신호는 알리지 않고 지금부터
        book.update(last=days[-1], since=days[-1], buy={}, sell={}, trades=[], outbox=[])
    at = {d: i for i, d in enumerate(days)}
    for i, day in enumerate(days):
        if day <= book["last"]:
            continue
        for k, side in (("buy", 1), ("sell", -1)):
            p = book[k]
            if p.get("exit_day"):               # 어제 정리 신호 → 오늘 종가에 나옴
                e = at.get(p["day"])
                entry = float(c[e]) if e is not None else p["entry"]
                book["trades"].append(dict(side=side, day=p["day"], entry=round(entry, 2), exit_day=day, exit=round(float(c[i]), 2), ret=round(ret_of(side, entry, c[i], p["bars"] + 1), 5)))
                p = book[k] = {}
            elif p.get("sig") and not p.get("day"):   # 어제 신호 → 오늘 종가에 들어감
                p.update(day=day, entry=round(float(c[i]), 2), bars=0)
            elif p.get("day"):
                p["bars"] += 1
                if p["bars"] >= HOLD if side > 0 else c[i] > L["m120"][i]:
                    p["exit_day"] = day
                    e = at.get(p["day"])
                    book["outbox"].append(dict(kind="out", side=side, day=day, sig=p["sig"], bars=p["bars"], ret=round(ret_of(side, float(c[e]) if e is not None else p["entry"], c[i], p["bars"]), 5)))
            if not p and L[k][i]:
                p.update(sig=day)
                book["outbox"].append(dict(kind="in", side=side, day=day, a=round(float(L["a"][i]) * 100, 1)))
        book["last"] = day
    book["now"] = dict(a=round(float(L["a"][-1]) * 100, 1), b=round(float(L["b"][-1]) * 100, 1), gap=round(float(L["gap"][-1]) * 100, 1), gap2=round(float(L["gap2"][-1]) * 100, 1),
                       rise=bool(L["rise"][-1]), fall=bool(L["fall"][-1]), price=round(float(c[-1]), 2))


def finished(df: pd.DataFrame, now: datetime | None = None) -> tuple[list[str], list[float]]:
    """야후 일봉에서 끝난 봉만 (오늘 봉은 뉴욕 16:20부터)."""
    ny = pd.Timestamp(now or datetime.now(timezone.utc)).tz_convert("America/New_York")
    day = pd.to_datetime(df["ts_utc"], unit="s", utc=True).dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d")
    ok = (day < ny.strftime("%Y-%m-%d")) | ((day == ny.strftime("%Y-%m-%d")) & ((ny.hour, ny.minute) >= (16, 20)))
    return day[ok].tolist(), df["close"][ok].astype(float).tolist()


def update(state: dict) -> list[str]:
    from futures_engine.engine import yahoo_history
    df = yahoo_history(SYMBOL, "4y", "1d")
    days, close = finished(df) if not df.empty else ([], [])
    if len(days) < NEED:
        return ["원유 일봉: 시세를 받지 못함"]
    step(state.setdefault(KEY, {}), days, close)
    return []


def text(x: dict, price: float | None = None) -> str:
    now = f" · 원유 선물 지금 {price:,.2f}" if price else ""
    if x["kind"] == "out":
        r = x["ret"] * 100
        head = "🛢 <b>원유 일봉 매수 — 정리할 때</b> (60거래일 지남)" if x["side"] > 0 else "🛢⚠️ <b>원유 일봉 매도(참고) — 정리할 때</b> (120일선 위로 마감)"
        return f"{head}\n   {x['sig'][5:]} 신호 · {x['bars']}거래일 보유 · {mark(r, 1)} <b>{pct(r, 1)}</b> (원유 ETF 기준){now}"
    slope = f"200일선 1달 변화 {pct(x['a'], 1)}"
    if x["side"] > 0:
        return (f"🛢 <b>원유 일봉 🔼 매수 신호</b> ({x['day'][5:]} 종가)\n   10일선이 40일선 위로 · {slope}{now}\n   ⏰ 60거래일(약 3달) 보유 뒤 정리 — 그때 다시 알림"
                "\n   41년 시험: 54번 승률 70% · 1번당 +9.1% (2013년 이후 +6.3%)\n   ⚠️ 손절 없는 방식 · 가장 나쁜 거래 -20% · 선물이면 월물을 두세 번 갈아타야 함 → 작게")
    return (f"🛢⚠️ <b>원유 일봉 🔽 매도 신호 (참고)</b> ({x['day'][5:]} 종가)\n   20일선이 120일선 아래로 · {slope}{now}\n   ⏰ 종가가 120일선 위로 올라오면 정리 — 그때 다시 알림"
            "\n   41년 시험: 13번뿐 · 절반은 손해, 폭락 때만 크게 범 · 가장 나쁜 거래 -13%\n   ⚠️ 확인이 부족한 규칙 → 원유를 들고 있으면 줄일지 살펴보는 신호로")


def summary(state: dict) -> dict | None:
    b = state.get(KEY)
    if not b or "last" not in b:
        return None
    week = (datetime.now(KST) - timedelta(days=7)).strftime("%Y-%m-%d")
    price = (b.get("now") or {}).get("price")
    out = dict(since=b["since"], last=b["last"], now=b.get("now"))
    for k, side in (("buy", 1), ("sell", -1)):
        tr, p = [t for t in b["trades"] if t["side"] == side], b[k]
        out[k] = dict(n=len(tr), win=sum(t["ret"] > 0 for t in tr), total_pct=round(sum(t["ret"] for t in tr) * 100, 2), week_pct=round(sum(t["ret"] for t in tr if t["exit_day"] > week) * 100, 2),
                      pos=dict(sig=p["sig"], day=p.get("day"), entry=p.get("entry"), bars=p.get("bars"), pnl_pct=round(side * (price / p["entry"] - 1) * 100, 2) if p.get("entry") and price else None) if p else None,
                      trades=[dict(day=t["day"], exit_day=t["exit_day"], ret_pct=round(t["ret"] * 100, 2)) for t in tr[-6:][::-1]])
    return out
