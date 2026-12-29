"""🟢🔥 코스피 장기 상승 매수 알림 + 📉 코스피 우량주 과매도 매수 알림 + 👀 코스닥 지켜볼 종목 (깃허브 액션, 평일 장 마감 뒤 하루 한 번).

- 규칙과 근거: futures_engine/long_engine.py
- track/long_signals.csv 에 보낸 신호를 남겨 같은 신호를 두 번 보내지 않고, 코스피 신호는 매도 조건이 나오면 한 번 알림
- 신호가 없는 날은 메시지를 보내지 않음
- 📒 코스피 15>50 돌파 모의 계좌(futures_engine/cross_paper.py)를 track/cross_paper.json 에 기록 (알림 없음)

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
from futures_engine import cross_paper
from futures_engine import long_engine as L
from quiet import hold
from signfmt import mark

LOG = Path("track/long_signals.csv")
COLS = ["date", "market", "code", "name", "kind", "price", "sell_date", "ret_pct"]
DIP_SHOW = 10         # 메시지에 이름을 보여 줄 과매도 종목 수 (기록은 모두 남김)
CATCH_UP = 3          # 실행을 건너뛴 날이 있으면 최근 3거래일까지 챙김
# 200일선 상태별 과거 성적 (코스피 2005~2026, 비용 뺌, research_recheck): (승률 %, 1번당 평균 %, 시장보다 %)
TREND = {"up": "200일선 상승", "flat": "200일선 평평", "down": "200일선 하락"}
TREND_STAT = {"stable": {"flat": (34, 5.7, 2.2), "up": (47, 16.0, 7.4)},
              "big": {"flat": (44, 18.6, 12.0), "up": (39, 8.8, 5.4)},
              "dip": {"down": (68, 6.8, 2.0), "flat": (64, 4.5, -0.6), "up": (72, 6.8, 3.6)}}
KIND = {"stable": "🟢 안정형", "big": "🔥 대박형", "dip": "📉 과매도 우량주"}


def load_log() -> pd.DataFrame:
    return pd.read_csv(LOG, dtype={"code": str, "sell_date": str}) if LOG.exists() else pd.DataFrame(columns=COLS)


def trend_line(r: dict) -> str:
    """종목 밑에 붙이는 200일선 상태 한 줄. 코스닥은 확인한 숫자가 없어 상태만."""
    t = r.get("trend")
    if not t:
        return ""
    stat = TREND_STAT[r["kind"]].get(t) if r["market"] == "KOSPI" else None
    if not stat:
        return f"\n   └ {TREND[t]}"
    win, avg, over = stat
    face = "👍" if over >= 3 else "➖" if over >= 1 else "⚠️"
    return f"\n   └ {TREND[t]} {face} 과거 이 상태: 승률 {win}% · 1번당 {avg:+.1f}% (시장보다 {over:+.1f}%)"


def new_rows(raw: dict, p: dict, s: dict, mkt: str, names: dict, log: pd.DataFrame, days: list[str]) -> list[dict]:
    done = set(zip(log.date, log.code))
    rows = []
    for day in days:
        for sym in s["event"].columns[s["event"].loc[day]]:
            code = sym[:-3]
            if (day, code) in done:
                continue
            rows.append(dict(date=day, market=mkt, code=code, name=names[sym], kind="stable" if s["stable"].at[day, sym] else "big",
                             price=round(float(raw["close"].at[day, sym])), atr=float(s["atr"].at[day, sym]) * 100, trend=L.trend200(p, sym, day)))
    return rows


def dip_rows(raw: dict, p: dict, rank: pd.DataFrame, names: dict, log: pd.DataFrame, days: list[str]) -> list[dict]:
    """과매도 새 신호 (많이 빠진 것부터). 아직 매도 알림이 안 나간 종목과, 늦게 확인했는데 벌써 팔 때가 된 종목은 뺌."""
    q = L.dips(p, rank)
    mine = log[log.kind == "dip"]
    done, held = set(zip(mine.date, mine.code)), set(mine.code[mine.sell_date.isna()])
    rows = []
    for day in days:
        for sym in q["event"].columns[q["event"].loc[day]]:
            code = sym[:-3]
            if (day, code) in done or code in held or L.dip_exit(p, sym, day):
                continue
            held.add(code)
            rows.append(dict(date=day, market="KOSPI", code=code, name=names[sym], kind="dip", price=round(float(raw["close"].at[day, sym])),
                             dev=float(q["dev"].at[day, sym]) * 100, rsi=float(q["rsi"].at[day, sym]), trend=L.trend200(p, sym, day)))
    return sorted(rows, key=lambda r: r["dev"])


def dip_sells(p: dict, log: pd.DataFrame) -> list[dict]:
    out = []
    for i, r in log[(log.kind == "dip") & log.sell_date.isna()].iterrows():
        sym = r.code + ".KS"
        hit = L.dip_exit(p, sym, r.date) if sym in p["close"] else None
        if hit:
            o = p["open"][sym].loc[lambda x: x.index > r.date].dropna()
            ret = (p["close"][sym].ffill()[hit[0]] / o.iloc[0] - 1) * 100
            out.append(dict(i=i, name=r["name"], code=r.code, bought=r.date, day=hit[0], ret=round(float(ret), 1), why=hit[1]))
    return out


def sells(p: dict, log: pd.DataFrame, days: list[str]) -> list[dict]:
    out = []
    for i, r in log[(log.market == "KOSPI") & (log.kind != "dip") & log.sell_date.isna()].iterrows():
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


def message(day: str, buys: list[dict], watch: list[dict], outs: list[dict], dips: list[dict] = (), dip_outs: list[dict] = ()) -> str:
    def late_mark(r: dict) -> str:
        return f" · ⏰ {r['date'][5:]} 신호(늦게 도착)" if r["date"] != day else ""

    def line(r: dict, tail: str = "") -> str:
        late = late_mark(r)
        return f"• <b>{html.escape(r['name'])}</b> ({r['code']}) {r['price']:,}원 · 하루 움직임 {r['atr']:.1f}%{late}{tail}{trend_line(r)}"

    title = "📈 <b>장기 상승 알림</b>" if buys or watch or outs else "📉 <b>과매도 우량주 알림</b>"
    parts = [f"{title} · {day[5:]} 종가 기준"]
    for k, info in (("stable", "1년 최고가를 조용히 넘음 · 시험 승률 46%, 평균 +12%"), ("big", "2년 최고가를 급등 없이 넘음 · 시험 승률 40%, 평균 +12%")):
        rows = [r for r in buys if r["kind"] == k]
        if rows:
            parts.append(f"<b>{KIND[k]} 매수 신호</b> (코스피)\n<i>{info}</i>\n" + "\n".join(map(line, rows)))
    if buys:
        parts.append("👉 다음 날 시가 매수 · 한 종목에 투자금의 1/20 이하\n"
                     "👉 매도: 상승 추세선과 120일선보다 모두 아래로 마감하면 다시 알려 드려요\n"
                     "⚠️ 절반 넘게 손해로 끝나고, 크게 오른 몇 종목이 수익을 만드는 방식이에요")
    if dips:
        parts.append(f"<b>{KIND['dip']} 매수 신호</b> (코스피 거래대금 100위 안)\n<i>짧은 기간에 너무 많이 빠진 큰 종목 · 시험(2020~) 승률 66%, 평균 +5.2%</i>\n" + "\n".join(
            f"• <b>{html.escape(r['name'])}</b> ({r['code']}) {r['price']:,}원 · 20일선보다 {r['dev']:.0f}% · RSI {r['rsi']:.0f}{late_mark(r)}{trend_line(r)}" for r in dips[:DIP_SHOW])
            + (f"\n…그 밖에 {len(dips) - DIP_SHOW}종목 (덜 빠진 종목)" if len(dips) > DIP_SHOW else "")
            + "\n\n👉 다음 날 시가 매수 · 한 종목에 투자금의 1/20 이하, 한꺼번에 최대 6종목 (위에 있는 것부터)\n"
              "👉 매도: 20일선을 회복하거나 20거래일이 지나면 다시 알려 드려요\n"
              "⚠️ 손절이 없는 방식이라 한 종목이 -40%까지 간 적이 있어요. 폭락장에는 신호가 한꺼번에 몰려요")
    if dip_outs:
        parts.append("🔴 <b>과매도 매도 신호</b> (산 종목만 확인)\n<i>다음 날 시가 매도</i>\n" + "\n".join(
            f"• <b>{html.escape(r['name'])}</b> ({r['code']}) {r['why']} · {r['bought'][5:]} 신호 뒤 {mark(r['ret'], 1)} {r['ret']:+.1f}%" for r in dip_outs))
    if outs:
        parts.append("🔴 <b>매도 신호</b> (코스피 · 산 종목만 확인)\n<i>상승 추세선과 120일선 아래로 마감 → 다음 날 시가 매도</i>\n" + "\n".join(
            f"• <b>{html.escape(r['name'])}</b> ({r['code']}) {r['bought'][5:]} 신호 뒤 {mark(r['ret'], 1)} {r['ret']:+.1f}%" for r in outs))
    if watch:
        parts.append("👀 <b>코스닥 지켜볼 종목</b> (매수 신호 아님)\n<i>시험 승률 38%로 낮아 참고만 · 매도 알림 없음</i>\n"
                     + "\n".join(line(r, f" · {KIND[r['kind']]}") for r in watch))
    return "\n\n".join(parts)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if hold() and not args.dry_run:
        print("밤 0~7시라 보내지도 기록하지도 않음 → 다음 실행 때 보냄")
        return 0
    log, listing = load_log(), L.stock_list()
    first_run = log.empty
    found, outs, dips, dip_outs, day, failed = {}, [], [], [], "", []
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
        s = L.signals(p, mkt)
        found[mkt] = new_rows(raw, p, s, mkt, names, log, days)
        if mkt == "KOSPI":
            outs = sells(p, log, days)
            dip_outs = dip_sells(p, log)
            dips = dip_rows(raw, p, s["rank"], names, log, days)
            try:
                print("📒 15>50 모의:", cross_paper.summary(cross_paper.update(p, s, names, save=not args.dry_run)))
            except Exception as exc:  # noqa: BLE001  모의 기록이 잘못돼도 알림은 그대로 보냄
                print("::warning::15>50 모의 기록 실패:", repr(exc)[:200])
    buys, watch = found.get("KOSPI", []), found.get("KOSDAQ", [])
    print(f"코스피 매수 {len(buys)} · 매도 {len(outs)} · 과매도 매수 {len(dips)} · 과매도 매도 {len(dip_outs)} · 코스닥 지켜볼 {len(watch)} · 실패 {failed}")
    if buys or watch or outs or dips or dip_outs:
        ok = send(os.environ.get("TELEGRAM_BOT_TOKEN", "").strip(), os.environ.get("TELEGRAM_CHAT_ID", "").strip(), message(day, buys, watch, outs, dips, dip_outs), args.dry_run)
        if not ok:
            return 1          # 기록하지 않아 다음 실행 때 다시 보냄
        if not args.dry_run:
            for r in outs + dip_outs:
                log.loc[r["i"], ["sell_date", "ret_pct"]] = [r["day"], r["ret"]]
            log = pd.concat([log, pd.DataFrame(buys + dips + watch).reindex(columns=COLS)], ignore_index=True) if buys or dips or watch else log
            log.to_csv(LOG, index=False)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
