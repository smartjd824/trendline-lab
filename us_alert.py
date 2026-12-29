"""🇺🇸 미국 알림: 지수 ETF 200일선 ±3% · 대표 12종목 큰 양봉 (깃허브 액션, 미국 장 마감 뒤 아침 한 번).

- 규칙과 근거: futures_engine/us_engine.py
- track/us_signals.csv 에 보낸 신호를 남겨 두 번 보내지 않음. 지수는 상태가 바뀔 때만(첫 실행은 현재 상태 한 번), 큰 양봉은 60거래일 뒤 매도 알림

실행: python us_alert.py [--dry-run]   (--dry-run: 보내지도 기록하지도 않음)
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import pandas as pd

from futures_alert import send
from futures_engine import us_engine as U
from quiet import hold
from signfmt import mark

LOG = Path("track/us_signals.csv")
COLS = ["date", "code", "name", "kind", "price", "sell_date", "ret_pct"]     # kind: on · off(지수 상태) / surge(큰 양봉)
CATCH_UP = 3          # 실행을 건너뛴 날이 있으면 최근 3거래일까지 챙김


def load_log() -> pd.DataFrame:
    return pd.read_csv(LOG, dtype={"sell_date": str}) if LOG.exists() else pd.DataFrame(columns=COLS)


def index_rows(data: dict, log: pd.DataFrame) -> list[dict]:
    out = []
    for s, name in U.INDEX.items():
        if s not in data or len(data[s]) < U.MA_DAYS * 2:
            continue
        t = U.index_table(data[s]["raw"])
        last, kind = t.iloc[-1], "on" if t.on.iloc[-1] else "off"
        old = log[(log.code == s) & log.kind.isin(["on", "off"])]
        if len(old) and old.kind.iloc[-1] == kind:
            continue
        out.append(dict(date=t.index[-1], code=s, name=name, kind=kind, price=round(float(last.close), 1), first=old.empty,
                        buy=last.ma * (1 + U.BAND), sell=last.ma * (1 - U.BAND)))
    return out


def surge_rows(data: dict, log: pd.DataFrame) -> tuple[list[dict], list[dict]]:
    buys, sells = [], []
    qqq = data["QQQ"]["close"]
    mine = log[log.kind == "surge"]
    done = set(zip(mine.date, mine.code))
    for s, name in U.STOCKS.items():
        if s not in data:
            continue
        d = data[s]
        t = U.surge(d, qqq)
        for day in t.index[-(CATCH_UP if len(log) else 1):]:
            if t.signal[day] and (day, s) not in done:
                buys.append(dict(date=day, code=s, name=name, kind="surge", price=round(float(d.raw[day]), 2), up=t.ret[day] * 100, vol=t.vol_x[day]))
        for i, r in mine[(mine.code == s) & mine.sell_date.isna()].iterrows():
            after = d[d.index > r.date]
            if len(after) >= U.HOLD:
                day = after.index[U.HOLD - 1]
                sells.append(dict(i=i, name=name, code=s, bought=r.date, day=day, ret=round(float((after.close[day] / after.open.iloc[0] - 1) * 100), 1)))
    return buys, sells


def message(day: str, idx: list[dict], buys: list[dict], sells: list[dict]) -> str:
    late = lambda r: f" · ⏰ {r['date'][5:]} 신호(늦게 도착)" if r["date"] != day else ""
    parts = [f"🇺🇸 <b>미국 알림</b> · {day[5:]} 종가 기준"]
    if idx:
        rows = []
        for r in idx:
            on = r["kind"] == "on"
            head = ("🟢 보유 중" if on else "⚪ 쉬는 중") if r["first"] else ("🟢 사기 신호" if on else "🔴 팔기 신호")
            line = f"파는 선 {r['sell']:,.0f}" if on else f"다시 사는 선 {r['buy']:,.0f}"
            rows.append(f"• <b>{r['name'].replace('&', '&amp;')}</b> {head} · 종가 {r['price']:,.0f} · {line}")
        parts.append("<b>지수 ETF — 200일선 ±3%</b>\n" + "\n".join(rows) + "\n<i>200일선보다 3% 위면 사고 3% 아래면 팔기 · 큰 폭락을 피하는 용도 (계속 오르는 장에서는 그냥 보유보다 덜 벌 수 있어요)</i>")
    if buys:
        parts.append("🚀 <b>큰 양봉 매수 신호</b>\n" + "\n".join(f"• <b>{r['name']}</b> ({r['code']}) ${r['price']:,.2f} · 하루 {r['up']:+.1f}% · 거래량 {r['vol']:.1f}배{late(r)}" for r in buys)
                     + "\n👉 다음 날 시가 매수 · 60거래일(약 3달) 뒤 매도 알림\n<i>시험(2016~): 승률 68%, 평균 +11.7% (아무 날 사면 +8.1%) · 3번 중 1번은 손해라 6~10칸으로 나눠 사기</i>")
    if sells:
        parts.append("🔴 <b>큰 양봉 매도 (60거래일 지남 · 산 종목만 확인)</b>\n" + "\n".join(
            f"• <b>{r['name']}</b> ({r['code']}) {r['bought'][5:]} 신호 뒤 {mark(r['ret'], 1)} {r['ret']:+.1f}%" for r in sells) + "\n👉 다음 날 시가 매도")
    return "\n\n".join(parts)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if hold() and not args.dry_run:
        print("밤 0~7시라 보내지도 기록하지도 않음 → 다음 실행 때 보냄")
        return 0
    log = load_log()
    data = U.fetch(list(U.INDEX), "10y") | U.fetch(["QQQ", *U.STOCKS], "3y")
    missing = [s for s in ["QQQ", *U.INDEX, *U.STOCKS] if s not in data]
    if "QQQ" not in data:
        print("QQQ 시세를 받지 못해 다음 실행 때 다시 확인")
        return 1
    day = data["QQQ"].index[-1]
    idx = index_rows(data, log)
    buys, sells = surge_rows(data, log)
    print(f"마지막 날 {day} · 지수 {len(idx)} · 큰 양봉 {len(buys)} · 매도 {len(sells)} · 못 받음 {missing}")
    if idx or buys or sells:
        if not send(os.environ.get("TELEGRAM_BOT_TOKEN", "").strip(), os.environ.get("TELEGRAM_CHAT_ID", "").strip(), message(day, idx, buys, sells), args.dry_run):
            return 1          # 기록하지 않아 다음 실행 때 다시 보냄
        if not args.dry_run:
            for r in sells:
                log.loc[r["i"], ["sell_date", "ret_pct"]] = [r["day"], r["ret"]]
            if idx or buys:
                log = pd.concat([log, pd.DataFrame(idx + buys).reindex(columns=COLS)], ignore_index=True)
            log.to_csv(LOG, index=False)
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
