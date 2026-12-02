"""가상 매매: '알림을 받고 10분 뒤에 샀다/팔았다'고 가정한 기록.

- 체결가: 알림이 실제로 나간 시각 + 10분의 1분봉 시가 (1분봉은 매 실행 때 저장되는 원래 가격)
- 계약: 금·나스닥 = 마이크로 2계약(절반 매도 구조), 크루드 오일 = 마이크로 1계약
- 비용: 진입·청산 각 1틱 미끄러짐 + 마이크로 왕복 수수료 (손절은 1틱 더)
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd

KST = timezone(timedelta(hours=9))
DELAY = 600   # 10분
BUY_KINDS = ("BUY",)
SELL_KINDS = ("HALF", "SELL_ALL", "SELL_REST", "STOP")


def book(state: dict) -> dict:
    return state.setdefault("paper", {"open": {}, "closed": [], "queue": []})


def queue_actions(state: dict, items: list[tuple[dict, dict]], send_ts: int | None) -> None:
    """보낸(또는 밤이라 보류된) 매수·매도 신호를 가상 체결 대기열에 넣음. send_ts=None이면 보낼 때 채움."""
    q = book(state)["queue"]
    for s, e in items:
        if e["kind"] in BUY_KINDS or e["kind"] in SELL_KINDS:
            q.append(dict(code=s["code"], kind=e["kind"], signal_ts=e["ts"], bar_kst=e["bar_kst"],
                          atr=(e["price"] - e["pullback"]) / 0.25 if e.get("pullback") else None,
                          send_ts=send_ts))


def mark_sent(state: dict, send_ts: int) -> None:
    for a in book(state)["queue"]:
        if a.get("send_ts") is None:
            a["send_ts"] = send_ts


def _fill_price(store: Path, symbol: str, ts: int) -> tuple[float, int] | None:
    p = store / "continuous" / f"{symbol.replace('=', '_')}_1m.csv.gz"
    if not p.exists():
        return None
    d = pd.read_csv(p)
    after = d[d["ts_utc"] >= ts]
    if after.empty:
        return None
    r = after.iloc[0]
    return float(r["open"]), int(r["ts_utc"])


def resolve(state: dict, store: Path, specs: dict[str, dict], now_ts: int) -> list[str]:
    """체결 시각(보낸 시각+10분)이 지난 대기 건을 1분봉으로 체결. 확정된 매도 결과 문구를 돌려줌."""
    b = book(state)
    msgs = []
    keep = []
    blocked: set[str] = set()   # 앞선 건이 아직 체결 안 됐으면 같은 종목 뒤 건도 기다림 (순서 유지)
    for a in b["queue"]:
        if a["code"] in blocked or a.get("send_ts") is None or a["send_ts"] + DELAY > now_ts - 60:
            keep.append(a)
            blocked.add(a["code"])
            continue
        spec = specs[a["code"]]
        fp = _fill_price(store, spec["symbol"], a["send_ts"] + DELAY)
        if fp is None:
            keep.append(a)
            blocked.add(a["code"])
            continue
        px, fill_ts = fp
        fill_kst = datetime.fromtimestamp(fill_ts, KST).strftime("%m-%d %H:%M")
        pos = b["open"].get(a["code"])
        if a["kind"] in BUY_KINDS:
            if pos:   # 이미 가상 보유 중이면 무시
                continue
            units = ["A", "B"] if spec["exit_mode"] == "half" else ["A"]
            risk = 1.5 * a["atr"] if a.get("atr") else None
            b["open"][a["code"]] = dict(entry=px, entry_kst=fill_kst, units=units, risk=risk, signal_kst=a["bar_kst"])
            continue
        if not pos:
            continue
        close_units = {"HALF": ["A"], "SELL_ALL": ["A", "B"], "SELL_REST": ["B"], "STOP": ["A", "B"]}[a["kind"]]
        closing = [u for u in pos["units"] if u in close_units]
        if not closing:
            continue
        tick, mtv = spec["tick"], spec["micro_tick_value"]
        slip = 2 + (1 if a["kind"] == "STOP" else 0)
        per = ((px - pos["entry"]) / tick - slip) * mtv - spec["comm_micro"]
        usd = per * len(closing)
        r = ((px - pos["entry"]) / pos["risk"]) if pos.get("risk") else None
        pos["units"] = [u for u in pos["units"] if u not in closing]
        label = {"HALF": "절반 매도", "SELL_ALL": "전부 매도", "SELL_REST": "나머지 매도", "STOP": "손절"}[a["kind"]]
        rec = dict(code=a["code"], name=spec["name"], icon=spec["icon"], micro=spec["micro"], kind=label,
                   entry=round(pos["entry"], spec["decimals"]), exit=round(px, spec["decimals"]),
                   entry_kst=pos["entry_kst"], exit_kst=fill_kst, qty=len(closing),
                   usd=round(usd, 1), r=round(r, 2) if r is not None else None)
        b["closed"].append(rec)
        if not pos["units"]:
            del b["open"][a["code"]]
        tot = sum(x["usd"] for x in b["closed"])
        wins = sum(1 for x in b["closed"] if x["usd"] > 0)
        msgs.append(
            f"📒 <b>가상 매매 결과</b> (신호 받고 10분 뒤 체결 가정)\n"
            f"{spec['icon']} <b>{spec['name']}</b> {label} · {spec['micro']} {len(closing)}계약\n"
            f"   매수 {pos['entry']:,.{spec['decimals']}f} ({pos['entry_kst']}) → 매도 {px:,.{spec['decimals']}f} ({fill_kst})\n"
            f"   이번 손익 <b>{'+' if usd >= 0 else ''}${usd:,.0f}</b>" + (f" ({'+' if r >= 0 else ''}{r:.2f}R)" if r is not None else "") + "\n"
            f"   누적 가상 손익 <b>{'+' if tot >= 0 else ''}${tot:,.0f}</b> · {len(b['closed'])}건 중 이익 {wins}건")
    b["queue"] = keep
    return msgs


def open_line(state: dict, s: dict) -> str | None:
    """매도 알림에 붙일 '가상 보유 손익 (현재가 기준)' 한 줄."""
    pos = book(state)["open"].get(s["code"])
    if not pos:
        return None
    n = len(pos["units"])
    usd = (s["price"] - pos["entry"]) / s["tick"] * s["micro_tick_value"] * n
    return (f"📒 가상 보유: {s['micro']} {n}계약 @ {pos['entry']:,} ({pos['entry_kst']}) → 현재 {s['price']:,} "
            f"({'+' if usd >= 0 else ''}${usd:,.0f}, 비용 전) · 확정은 이 알림 10분 뒤 가격으로")


def summary(state: dict) -> dict[str, Any]:
    b = book(state)
    tot = sum(x["usd"] for x in b["closed"])
    return dict(open={k: dict(entry=v["entry"], entry_kst=v["entry_kst"], units=len(v["units"])) for k, v in b["open"].items()},
                closed=b["closed"][-30:][::-1], total_usd=round(tot, 1), n=len(b["closed"]),
                wins=sum(1 for x in b["closed"] if x["usd"] > 0), queued=len(b["queue"]))
