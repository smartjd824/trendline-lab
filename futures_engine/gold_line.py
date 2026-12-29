"""🥇📐 금 1시간봉 노란선 돌파 — 매수·매도(숏)·24시간 뒤 청산 알림과 모의 기록.

규칙 (research_pat_yellow2 · research_alert_delay)
- 고점 3번 이상 닿은 하락 노란선 위로 1시간봉 마감 → 매수 / 저점 3번 이상 닿은 상승 노란선 아래로 마감 → 매도(숏)
- 다음 봉 시가에 들어가고, 신호 봉이 끝난 때부터 24시간 뒤 청산. 그 전에 반대 신호가 나오면 청산하고 반대로
- 이미 같은 방향이면 새 신호는 무시. 손절 없음
- 큰 흐름 하락(일봉 50일선 < 200일선)일 때 들어간 거래는 진입·청산 모두 알리지 않고 기록만 (research_short_deep·last, 2006~26년: 하락 때 매수 −0.02% · 숏 −0.07%, 그 밖 매수 +0.20% · 숏 +0.15%)
- 비용: 왕복 1.5bp + 보유 비용(연 매수 3.7% · 숏 −2%(받음))

기록은 알림이 늦어도 제때(다음 봉 시가) 체결했다고 봄. 실행이 늦거나 빠져도 빠진 봉부터 이어서 처리.
알림은 보내는 데 성공할 때까지 outbox에 남고, 그 사이 이미 청산된 거래는 알리지 않음(기록만).
"""

from __future__ import annotations

import html
from datetime import datetime, timedelta, timezone

from signfmt import mark

KST = timezone(timedelta(hours=9))
CODE = "GC"
HOUR, HOLD = 3600, 24 * 3600
COST, LONG, SHORT = 1.5e-4, .037, -.02
KEY = "paper_gold_line"
TEST = "2006~26년 시험(큰 흐름 상승 때): 1번 평균 매수 +0.20% · 숏 +0.15% · 손절 없음 (작게)"


def kst(ts: int) -> str:
    return datetime.fromtimestamp(ts, KST).strftime("%m-%d %H:%M")


def ret_of(side: int, entry: float, px: float, sec: int) -> float:
    return side * (px / entry - 1) - COST - sec / 86400 / 365 * (LONG if side > 0 else SHORT)


def step(book: dict, ts: list[int], op: list[float], breaks: list[dict], alert: bool = True, rest: bool = False) -> None:
    """ts·op: 1시간봉 시작 시각과 시가(마지막은 진행 중인 봉이어도 됨). breaks: 끝난 봉의 돌파 [{ts, side, touches, line, price, same}]. rest: 큰 흐름 하락이라 새 거래는 기록만."""
    if not ts:
        return
    if "last" not in book:                      # 처음이면 지난 신호는 알리지 않고 지금부터
        book.update(last=int(ts[-1]), since=int(ts[-1]), pos=None, trades=[], outbox=[])
        return
    sig, at = {b["ts"]: b for b in breaks}, dict(zip(ts, op))

    def close(j: int, why: str) -> None:
        p = book["pos"]
        entry = at.get(p["entry_ts"], p["entry"])     # 월물이 바뀌어 지난 가격이 보정됐으면 같은 기준으로
        t = dict(p, entry=round(entry, 1), exit_ts=int(ts[j]), exit=round(op[j], 1), why=why, ret=round(ret_of(p["side"], entry, op[j], ts[j] - p["entry_ts"]), 6))
        book["trades"].append(t)
        book["pos"] = None
        if alert and not p.get("quiet"):
            told = [x for x in book["outbox"] if not (x["kind"] == "in" and x["id"] == p["id"])]
            if len(told) == len(book["outbox"]):      # 진입 알림이 이미 나간 거래만 청산을 알림
                told.append(dict(kind="out", id=p["id"], **{k: t[k] for k in ("side", "entry", "exit", "exit_ts", "why", "ret")}))
            book["outbox"] = told

    for j in range(1, len(ts)):
        if ts[j] <= book["last"]:
            continue
        p, s = book["pos"], sig.get(ts[j - 1])
        flip = bool(p and s and s["side"] != p["side"])
        if p and (ts[j] >= p["due"] or flip):
            close(j, "반대 신호" if flip else "24시간 지남")
        if s and book["pos"] is None:
            due = int(s["ts"]) + HOUR + HOLD
            if ts[j] < due:
                book["pos"] = dict(id=int(s["ts"]), side=int(s["side"]), entry_ts=int(ts[j]), entry=round(float(op[j]), 1), due=due, touches=int(s["touches"]),
                                   line=round(float(s["line"]), 1), same=bool(s.get("same")), quiet=bool(rest))
                if alert and not rest:
                    book["outbox"].append(dict(kind="in", **book["pos"]))
        book["last"] = int(ts[j])


def update(state: dict, feed: dict, rest: bool = False) -> None:
    book = state.setdefault(KEY, {})
    step(book, feed["ts"], feed["open"], feed["breaks"], rest=rest)
    book["rest"] = bool(rest)


def text(x: dict, price: float) -> str:
    if x["kind"] == "out":
        r = x["ret"] * 100
        do = "매수한 것 팔기" if x["side"] > 0 else "숏 되사기"
        return (f"🥇 <b>금 노란선 청산 — {do}</b> ({x['why']})\n   {'매수' if x['side'] > 0 else '숏'} {x['entry']:,.1f} → {x['exit']:,.1f} · "
                f"{mark(r, 2)} <b>{r:+.2f}%</b> · 지금 {price:,.1f}")
    up = x["side"] > 0
    late = (price / x["entry"] - 1) * 100
    return (f"🥇 <b>금 노란선 {'🔼 매수' if up else '🔽 매도(숏)'} 신호</b> (1시간봉)\n   {'고점' if up else '저점'} {x['touches']}번 닿은 노란선 {x['line']:,.1f} {'위' if up else '아래'}로 마감 "
            f"· {kst(x['id'] + HOUR)}\n   기준 가격 {x['entry']:,.1f} · 지금 {price:,.1f} ({late:+.2f}%)\n   ⏰ 청산: <b>{kst(x['due'])}</b> (반대 신호가 나오면 더 일찍 · 휴장이면 다시 열릴 때) — 청산 때 다시 알림"
            f"\n   {html.escape(TEST)}" + ("\n   ⭐ 추세선 돌파(1시간봉 상급) 매수와 같은 신호" if x.get("same") else ""))


def summary(state: dict, price: float | None = None) -> dict | None:
    b = state.get(KEY)
    if not b or "last" not in b:
        return None
    tr = b["trades"]
    week = datetime.now(KST).timestamp() - 7 * 86400
    p = b["pos"]
    pos = None
    if p:
        pos = dict(side=p["side"], entry=p["entry"], entry_kst=kst(p["entry_ts"]), due_kst=kst(p["due"]), pnl_pct=round(p["side"] * (price / p["entry"] - 1) * 100, 2) if price else None)
    return dict(since=datetime.fromtimestamp(b["since"], KST).strftime("%Y-%m-%d %H:%M"), rest=bool(b.get("rest")), n=len(tr), win=sum(t["ret"] > 0 for t in tr), total_pct=round(sum(t["ret"] for t in tr) * 100, 2),
                week_pct=round(sum(t["ret"] for t in tr if t["exit_ts"] > week) * 100, 2), pos=pos,
                trades=[dict(side=t["side"], entry_kst=kst(t["entry_ts"]), exit_kst=kst(t["exit_ts"]), entry=t["entry"], exit=t["exit"], why=t["why"], ret_pct=round(t["ret"] * 100, 2)) for t in tr[-8:][::-1]])
