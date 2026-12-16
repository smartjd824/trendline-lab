"""가상 매매: '알림을 받고 10분 뒤에 샀다/팔았다'고 가정한 기록 — 전략별로 따로 기록.

- 체결가: 알림이 실제로 나간 시각 + 10분의 1분봉 시가 (1분봉은 매 실행 때 저장되는 원래 가격)
- 기울기 전략(BOOK_SLOPE): 금·나스닥 = 마이크로 2계약(절반 매도 구조), 크루드 오일 = 1계약
- 사다리 전략(BOOK_LADDER, 금): 마이크로 1계약
- 비용: 진입·청산 각 1틱 미끄러짐 + 마이크로 왕복 수수료 (손절은 1틱 더)
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from signfmt import pl_usd
import pandas as pd

KST = timezone(timedelta(hours=9))
DELAY = 600   # 10분
BOOK_SLOPE, BOOK_LADDER, BOOK_RECLAIM, BOOK_SHORT, BOOK_BREAKOUT = "paper", "paper_ladder", "paper_reclaim", "paper_short", "paper_breakout"
BOOK_REVERSAL, BOOK_DIP, BOOK_TLH, BOOK_TLD = "paper_reversal", "paper_dip", "paper_tl_hour", "paper_tl_day"
BOOKS = (BOOK_SLOPE, BOOK_LADDER, BOOK_RECLAIM, BOOK_SHORT, BOOK_BREAKOUT, BOOK_REVERSAL, BOOK_DIP, BOOK_TLH, BOOK_TLD)
BOOK_LABEL = {BOOK_SLOPE: "기울기 전략", BOOK_LADDER: "🪜 사다리 전략", BOOK_RECLAIM: "🔄 120선 회복 전략", BOOK_SHORT: "🔻 숏 전략(시험)",
              BOOK_BREAKOUT: "📈 일봉 돌파 전략", BOOK_REVERSAL: "🔁 초기 반전 전략", BOOK_DIP: "🎯 눌림 반등 전략",
              BOOK_TLH: "📐 추세선 돌파 (1시간봉)", BOOK_TLD: "📐 일봉 추세선 돌파"}
BUY_KINDS = ("BUY", "L_BUY", "R_BUY", "S_SHORT", "B_BUY", "V_BUY", "P_BUY", "Y_BUY", "Z_BUY")
ADD_KINDS = ("B_ADD", "V_ADD")   # 피라미딩 추가 매수 (보유 중일 때만)          # 진입 (숏은 매도 진입)
SELL_KINDS = ("HALF", "SELL_ALL", "SELL_REST", "STOP", "L_SELL", "L_STOP", "R_SELL", "R_STOP", "S_COVER", "S_STOP", "B_SELL", "B_STOP", "B_HALF", "B_HALF_TL", "B_SELL_REST", "V_SELL", "V_STOP", "P_SELL", "P_STOP", "Y_SELL", "Y_STOP", "Z_SELL", "Z_STOP")   # 청산
CLOSE_UNITS = {"HALF": ["A"], "SELL_ALL": ["A", "B"], "SELL_REST": ["B"], "STOP": ["A", "B"],
               "L_SELL": ["A", "B"], "L_STOP": ["A", "B"], "R_SELL": ["A", "B"], "R_STOP": ["A", "B"],
               "S_COVER": ["A", "B"], "S_STOP": ["A", "B"], "B_SELL": ["A", "B", "C"], "B_STOP": ["A", "B", "C"],
               "B_HALF": ["A", "C"], "B_HALF_TL": ["B"], "B_SELL_REST": ["B", "C"], "V_SELL": ["A", "C", "D"], "V_STOP": ["A", "C", "D"], "P_SELL": ["A"], "P_STOP": ["A"], "Y_SELL": ["A"], "Y_STOP": ["A"], "Z_SELL": ["A"], "Z_STOP": ["A"]}
LABEL = {"HALF": "절반 매도", "SELL_ALL": "전부 매도", "SELL_REST": "나머지 매도", "STOP": "손절",
         "L_SELL": "매도", "L_STOP": "비상 손절", "R_SELL": "매도", "R_STOP": "비상 손절", "S_COVER": "되사기(숏 청산)", "S_STOP": "숏 손절",
         "B_SELL": "전부 매도", "B_STOP": "손절", "B_HALF": "절반 매도(50일선)", "B_HALF_TL": "절반 매도(추세선)", "B_SELL_REST": "나머지 매도(추세선)", "V_SELL": "매도", "V_STOP": "비상 손절", "P_SELL": "매도", "P_STOP": "비상 손절", "Y_SELL": "매도", "Y_STOP": "손절", "Z_SELL": "매도", "Z_STOP": "손절"}
STOP_KINDS = ("STOP", "L_STOP", "R_STOP", "S_STOP", "B_STOP", "V_STOP", "P_STOP", "Y_STOP", "Z_STOP")


def side(key: str) -> int:
    """롱 = +1, 숏 = -1 (숏은 가격이 내려가면 이익)"""
    return -1 if key == BOOK_SHORT else 1


def book_of(kind: str) -> str:
    return (BOOK_LADDER if kind.startswith("L_") else BOOK_RECLAIM if kind.startswith("R_")
            else BOOK_SHORT if kind.startswith("S_") else BOOK_BREAKOUT if kind.startswith("B_")
            else BOOK_REVERSAL if kind.startswith("V_") else BOOK_DIP if kind.startswith("P_") else BOOK_TLH if kind.startswith("Y_") else BOOK_TLD if kind.startswith("Z_") else BOOK_SLOPE)


def book(state: dict, key: str = BOOK_SLOPE) -> dict:
    return state.setdefault(key, {"open": {}, "closed": [], "queue": []})


def queue_actions(state: dict, items: list[tuple[dict, dict]], send_ts: int | None) -> None:
    """보낸(또는 밤이라 보류된) 매수·매도 신호를 해당 전략의 가상 체결 대기열에 넣음. send_ts=None이면 보낼 때 채움."""
    for s, e in items:
        if e["kind"] in BUY_KINDS or e["kind"] in SELL_KINDS or e["kind"] in ADD_KINDS:
            book(state, book_of(e["kind"]))["queue"].append(
                dict(code=s["code"], kind=e["kind"], signal_ts=e["ts"], bar_kst=e["bar_kst"],
                     atr=(e["price"] - e["pullback"]) / 0.25 if e.get("pullback") else e.get("atr"), send_ts=send_ts))


def mark_sent(state: dict, send_ts: int) -> None:
    for key in BOOKS:
        for a in book(state, key)["queue"]:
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


def resolve(state: dict, store: Path, specs: dict[str, dict], now_ts: int, key: str = BOOK_SLOPE) -> list[str]:
    """체결 시각(보낸 시각+10분)이 지난 대기 건을 1분봉으로 체결. 확정된 매도 결과 문구를 돌려줌."""
    b = book(state, key)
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
            units = ["A", "B"] if (key == BOOK_SLOPE and spec["exit_mode"] == "half") or key == BOOK_BREAKOUT else ["A"]
            risk = 1.5 * a["atr"] if a.get("atr") else None
            b["open"][a["code"]] = dict(entry=px, entry_kst=fill_kst, units=units, risk=risk, signal_kst=a["bar_kst"])
            continue
        if a["kind"] in ADD_KINDS:
            if pos:
                u = next(x for x in ("C", "D", "E") if x not in pos["units"] and x not in pos.get("uent", {}))
                pos["units"].append(u)
                pos.setdefault("uent", {})[u] = px
                msgs.append(f"📒 <b>가상 추가 매수 · {BOOK_LABEL[key]}</b> {spec['icon']} {spec['name']} {spec['micro']} 1계약 @ {px:,.{spec['decimals']}f} ({fill_kst}) "
                            f"· 지금 {len(pos['units'])}계약")
            continue
        if not pos:
            continue
        closing = [u for u in pos["units"] if u in CLOSE_UNITS[a["kind"]]]
        if not closing:
            continue
        tick, mtv = spec["tick"], spec["micro_tick_value"]
        slip = 2 + (1 if a["kind"] in STOP_KINDS else 0)
        sg = side(key)
        uent = pos.get("uent", {})
        usd = sum((sg * (px - uent.get(u, pos["entry"])) / tick - slip) * mtv - spec["comm_micro"] for u in closing)
        r = (sg * (px - pos["entry"]) / pos["risk"]) if pos.get("risk") else None
        pos["units"] = [u for u in pos["units"] if u not in closing]
        label = LABEL[a["kind"]]
        rec = dict(code=a["code"], name=spec["name"], icon=spec["icon"], micro=spec["micro"], kind=label, strategy=BOOK_LABEL[key],
                   entry=round(pos["entry"], spec["decimals"]), exit=round(px, spec["decimals"]),
                   entry_kst=pos["entry_kst"], exit_kst=fill_kst, qty=len(closing),
                   usd=round(usd, 1), r=round(r, 2) if r is not None else None)
        b["closed"].append(rec)
        if not pos["units"]:
            del b["open"][a["code"]]
        tot = sum(x["usd"] for x in b["closed"])
        wins = sum(1 for x in b["closed"] if x["usd"] > 0)
        msgs.append(
            f"📒 <b>가상 매매 결과 · {BOOK_LABEL[key]}</b> (신호 받고 10분 뒤 체결 가정)\n"
            f"{spec['icon']} <b>{spec['name']}</b> {label} · {spec['micro']} {len(closing)}계약\n"
            + (f"   숏 {pos['entry']:,.{spec['decimals']}f} ({pos['entry_kst']}) → 되사기 {px:,.{spec['decimals']}f} ({fill_kst})\n" if sg < 0 else
             f"   매수 {pos['entry']:,.{spec['decimals']}f} ({pos['entry_kst']}) → 매도 {px:,.{spec['decimals']}f} ({fill_kst})\n")
            + f"   이번 손익 <b>{pl_usd(usd)}</b>" + (f" ({'+' if r > 0 else ''}{r:.2f}R)" if r is not None else "") + "\n"
            f"   이 전략 누적 가상 손익 <b>{pl_usd(tot)}</b> · {len(b['closed'])}건 중 이익 {wins}건 · 손해 {len(b['closed']) - wins}건")
    b["queue"] = keep
    return msgs


def open_line(state: dict, s: dict, key: str = BOOK_SLOPE) -> str | None:
    """매도 알림에 붙일 '가상 보유 손익 (현재가 기준)' 한 줄."""
    pos = book(state, key)["open"].get(s["code"])
    if not pos:
        return None
    n = len(pos["units"])
    usd = sum(side(key) * (s["price"] - pos.get("uent", {}).get(u, pos["entry"])) / s["tick"] * s["micro_tick_value"] for u in pos["units"])
    return (f"📒 가상 {'숏 ' if key == BOOK_SHORT else ''}보유: {s['micro']} {n}계약 @ {pos['entry']:,} ({pos['entry_kst']}) → 현재 {s['price']:,} "
            f"({pl_usd(usd)}, 비용 전) · 확정은 이 알림 10분 뒤 가격으로")


def summary(state: dict, key: str = BOOK_SLOPE) -> dict[str, Any]:
    b = book(state, key)
    tot = sum(x["usd"] for x in b["closed"])
    return dict(label=BOOK_LABEL[key],
                open={k: dict(entry=v["entry"], entry_kst=v["entry_kst"], units=len(v["units"])) for k, v in b["open"].items()},
                closed=b["closed"][-30:][::-1], total_usd=round(tot, 1), n=len(b["closed"]),
                wins=sum(1 for x in b["closed"] if x["usd"] > 0), queued=len(b["queue"]))
