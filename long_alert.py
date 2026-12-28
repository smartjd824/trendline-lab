"""🟢🔥 코스피 장기 상승 매수 알림 + 👀 코스닥 지켜볼 종목 (깃허브 액션, 평일 장 마감 뒤 하루 한 번).

- 규칙과 근거: futures_engine/long_engine.py
- track/long_signals.csv 에 보낸 신호를 남겨 같은 신호를 두 번 보내지 않고, 코스피 신호는 매도 조건이 나오면 한 번 알림
- 신호가 없는 날은 메시지를 보내지 않음

실행: python long_alert.py [--dry-run]   (--dry-run: 보내지도 기록하지도 않음)
"""

from __future__ import annotations

import argparse
import html
import os
import sys
from pathlib import Path

import pandas as pd

from futures_alert import send
from futures_engine import long_engine as L
from signfmt import mark

LOG = Path("track/long_signals.csv")
COLS = ["date", "market", "code", "name", "kind", "price", "sell_date", "ret_pct"]
CATCH_UP = 3          # 실행을 건너뛴 날이 있으면 최근 3거래일까지 챙김
KIND = {"stable": "🟢 안정형", "big": "🔥 대박형"}


def load_log() -> pd.DataFrame:
    return pd.read_csv(LOG, dtype={"code": str, "sell_date": str}) if LOG.exists() else pd.DataFrame(columns=COLS)


def new_rows(raw: dict, p: dict, mkt: str, names: dict, log: pd.DataFrame, days: list[str]) -> list[dict]:
    s = L.signals(p, mkt)
    done = set(zip(log.date, log.code))
    rows = []
    for day in days:
        for sym in s["event"].columns[s["event"].loc[day]]:
            code = sym[:-3]
            if (day, code) in done:
                continue
            rows.append(dict(date=day, market=mkt, code=code, name=names[sym], kind="stable" if s["stable"].at[day, sym] else "big",
                             price=round(float(raw["close"].at[day, sym])), atr=float(s["atr"].at[day, sym]) * 100))
    return rows


def sells(p: dict, log: pd.DataFrame, days: list[str]) -> list[dict]:
    out = []
    for i, r in log[(log.market == "KOSPI") & log.sell_date.isna()].iterrows():
        sym = r.code + ".KS"
        if sym not in p["close"]:
            continue
        t = L.sell_table(p, sym)
        hit = [d for d in days if d > r.date and d in t.index and t.at[d, "sell"]]
        if not hit:
            continue
        o = p["open"][sym].loc[lambda x: x.index > r.date].dropna()
        ret = (t.at[hit[0], "close"] / o.iloc[0] - 1) * 100
        out.append(dict(i=i, name=r["name"], code=r.code, bought=r.date, day=hit[0], ret=round(float(ret), 1)))
    return out


def message(day: str, buys: list[dict], watch: list[dict], outs: list[dict]) -> str:
    def line(r: dict) -> str:
        late = f" · ⏰ {r['date'][5:]} 신호(늦게 도착)" if r["date"] != day else ""
        return f"• <b>{html.escape(r['name'])}</b> ({r['code']}) {r['price']:,}원 · 하루 움직임 {r['atr']:.1f}%{late}"

    parts = [f"📈 <b>장기 상승 알림</b> · {day[5:]} 종가 기준"]
    for k, info in (("stable", "1년 최고가를 조용히 넘음 · 시험 승률 46%, 평균 +12%"), ("big", "2년 최고가를 급등 없이 넘음 · 시험 승률 40%, 평균 +12%")):
        rows = [r for r in buys if r["kind"] == k]
        if rows:
            parts.append(f"<b>{KIND[k]} 매수 신호</b> (코스피)\n<i>{info}</i>\n" + "\n".join(map(line, rows)))
    if buys:
        parts.append("👉 다음 날 시가 매수 · 한 종목에 투자금의 1/20 이하\n"
                     "👉 매도: 상승 추세선과 120일선보다 모두 아래로 마감하면 다시 알려 드려요\n"
                     "⚠️ 절반 넘게 손해로 끝나고, 크게 오른 몇 종목이 수익을 만드는 방식이에요")
    if outs:
        parts.append("🔴 <b>매도 신호</b> (코스피 · 산 종목만 확인)\n<i>상승 추세선과 120일선 아래로 마감 → 다음 날 시가 매도</i>\n" + "\n".join(
            f"• <b>{html.escape(r['name'])}</b> ({r['code']}) {r['bought'][5:]} 신호 뒤 {mark(r['ret'], 1)} {r['ret']:+.1f}%" for r in outs))
    if watch:
        parts.append("👀 <b>코스닥 지켜볼 종목</b> (매수 신호 아님)\n<i>시험 승률 38%로 낮아 참고만 · 매도 알림 없음</i>\n"
                     + "\n".join(line(r) + f" · {KIND[r['kind']]}" for r in watch))
    return "\n\n".join(parts)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    log, listing = load_log(), L.stock_list()
    first_run = log.empty
    found, outs, day, failed = {}, [], "", []
    for mkt, m in L.MARKETS.items():
        g = listing[listing.market == mkt]
        names = {c + m["suffix"]: n for c, n in zip(g.code, g.name)}
        raw = L.fill_last_close(L.drop_unfinished(L.fetch(list(names))), {c + m["suffix"] for c in log.code[log.sell_date.isna()]})
        cover = raw["close"].shape[1] / len(names)
        p = L.panel(raw, use_adj=mkt == "KOSPI")
        days = list(p["close"].index[-(1 if first_run else CATCH_UP):])
        print(f"{mkt}: 시세 {cover * 100:.0f}% · 마지막 날 {days[-1] if days else '-'}")
        if cover < L.MIN_COVER or not days:
            failed.append(mkt)
            continue
        day = max(day, days[-1])
        found[mkt] = new_rows(raw, p, mkt, names, log, days)
        if mkt == "KOSPI":
            outs = sells(p, log, days)
    buys, watch = found.get("KOSPI", []), found.get("KOSDAQ", [])
    print(f"코스피 매수 {len(buys)} · 매도 {len(outs)} · 코스닥 지켜볼 {len(watch)} · 실패 {failed}")
    if buys or watch or outs:
        ok = send(os.environ.get("TELEGRAM_BOT_TOKEN", "").strip(), os.environ.get("TELEGRAM_CHAT_ID", "").strip(), message(day, buys, watch, outs), args.dry_run)
        if not ok:
            return 1          # 기록하지 않아 다음 실행 때 다시 보냄
        if not args.dry_run:
            for r in outs:
                log.loc[r["i"], ["sell_date", "ret_pct"]] = [r["day"], r["ret"]]
            log = pd.concat([log, pd.DataFrame(buys + watch).reindex(columns=COLS)], ignore_index=True) if buys or watch else log
            log.to_csv(LOG, index=False)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
