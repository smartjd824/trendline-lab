#!/usr/bin/env python3
"""주간 성적표 (일요일 저녁 텔레그램) — 한 주 흐름을 한 장으로.

  1. 순환 모의 포트폴리오: 시장별 후보 규칙의 '이번 주' 수익과 '규칙 고정 후' 순위  (track/forward_log.csv)
  2. 선물 가상 매매: 전략별 이번 주 확정 손익·건수와 누적                          (futures-data 브랜치 futures/state.json)
  3. 금+코인 4시간봉 양방향 모의 기록                                           (같은 state.json)
  4. 코스피 계좌 비교: 지금 알림만 / 15>50 돌파를 더한 것                          (track/cross_paper.json)

사용: python weekly_report.py [--futures-state futures_out/futures/state.json] [--dry]
"""

from __future__ import annotations

import argparse
import html
import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import pandas as pd

from quiet import hold
from signfmt import mark, pct, pl_pct, pl_usd

KST = timezone(timedelta(hours=9))
LOG_PATH = Path("track/forward_log.csv")
MKT = {"KOSPI": "🇰🇷 코스피", "KOSDAQ": "🚀 코스닥", "US": "🇺🇸 미국", "CRYPTO": "🪙 코인"}
BOOKS = (("paper", "기울기 전략"), ("paper_ladder", "🪜 사다리 전략"), ("paper_reclaim", "🔄 120선 회복 전략"), ("paper_short", "🔻 숏 전략(시험)"), ("paper_breakout", "📈 일봉 돌파 전략"), ("paper_reversal", "🔁 초기 반전 전략"), ("paper_dip", "🎯 눌림 반등 전략"), ("paper_tl_hour", "📐 추세선 돌파 (1시간봉)"), ("paper_tl_day", "📐 일봉 추세선 돌파"))
SITE_URL = "https://smartjd824.github.io/trendline-lab/"


def rotation_section(now: datetime) -> list[str]:
    if not LOG_PATH.exists():
        return ["(모의 포트폴리오 기록 없음)"]
    d = pd.read_csv(LOG_PATH)
    d["t"] = pd.to_datetime(d["run_at_kst"])
    week_ago = pd.Timestamp(now.replace(tzinfo=None)) - pd.Timedelta(days=7)
    L = []
    for m, g in d.groupby("market", sort=False):
        last_t = g["t"].max()
        cur = g[g["t"] == last_t]
        old_pool = g[g["t"] <= week_ago]
        old = old_pool[old_pool["t"] == old_pool["t"].max()] if not old_pool.empty else g[g["t"] == g["t"].min()]
        rows = []
        for _, r in cur.iterrows():
            # '이번 주' = 고정 후 수익의 한 주 변화 (시작 후 누적은 실행마다 과거 자료가 조금씩 달라 쓰지 않음)
            o = old[(old["candidate"] == r["candidate"]) & (old["rule"] == r["rule"])]
            sf = r["since_freeze_ret"] if pd.notna(r["since_freeze_ret"]) else None
            if o.empty or sf is None:
                wk = None
            else:
                so = o["since_freeze_ret"].iloc[0]
                so = 0.0 if pd.isna(so) else so
                wk = ((1 + sf / 100) / (1 + so / 100) - 1) * 100
            rows.append((r["candidate"], wk, sf))
        bh = next((x for x in rows if x[0] == "단순보유"), None)
        cands = sorted([x for x in rows if x[0] != "단순보유"], key=lambda x: -(x[2] if x[2] is not None else -1e9))
        days = int(cur["forward_days"].dropna().max()) if cur["forward_days"].notna().any() else 0
        L.append(f"<b>{MKT.get(m, m)}</b> <i>(이번 주 · 고정 후 {days}일)</i>")
        spread = len({round(x[2], 1) for x in cands if x[2] is not None}) > 1   # 모두 같으면(예: 전부 현금) 순위 없음
        for i, (name, wk, sf) in enumerate(cands):
            medal = ("🥇" if i == 0 else "🥈" if i == 1 else "🥉" if i == 2 else "▪️") if spread else "▪️"
            wk_t = pl_pct(wk) if wk is not None else "규칙 바뀜"
            sf_t = pct(sf) if sf is not None else "-"
            L.append(f"{medal} {html.escape(name)}: 이번 주 {wk_t} · 고정 후 {sf_t}")
        if bh:
            L.append(f"   ▫️ 단순보유: 이번 주 {pct(bh[1]) if bh[1] is not None else '-'} · 고정 후 {pct(bh[2]) if bh[2] is not None else '-'}")
        cur_row = next((x for x in cands if x[0] == "현재 규칙"), None)
        if cands and cur_row and cands[0][0] != "현재 규칙" and cands[0][2] is not None and cur_row[2] is not None:
            gap = cands[0][2] - cur_row[2]
            if gap >= 3:
                L.append(f"   💡 고정 후 '{html.escape(cands[0][0])}' 쪽이 현재 규칙보다 {gap:.1f}%p 앞섬")
        L.append("")
    return L


def _exit_dt(s: str, now: datetime) -> datetime:
    """'12-03 20:16' (연도 없음) → 미래가 되면 작년으로."""
    t = datetime.strptime(f"{now.year}-{s}", "%Y-%m-%d %H:%M").replace(tzinfo=KST)
    return t.replace(year=now.year - 1) if t > now + timedelta(days=1) else t


def futures_section(state_path: Path, now: datetime) -> list[str]:
    if not state_path.exists():
        return ["(선물 기록을 가져오지 못함)"]
    st = json.loads(state_path.read_text(encoding="utf-8"))
    L = []
    wk_all = tot_all = 0.0
    for key, label in BOOKS:
        b = st.get(key) or {}
        closed = b.get("closed", [])
        wk = [x for x in closed if _exit_dt(x["exit_kst"], now) >= now - timedelta(days=7)]
        wk_usd = sum(x["usd"] for x in wk)
        tot = sum(x["usd"] for x in closed)
        wk_all += wk_usd
        tot_all += tot
        wins = sum(1 for x in closed if x["usd"] > 0)
        L.append(f"<b>{label}</b>: 이번 주 {pl_usd(wk_usd)} ({len(wk)}건) · 누적 {pl_usd(tot)} ({len(closed)}건 중 이익 {wins}건)")
        for x in wk[-6:]:
            L.append(f"   {mark(x['usd'], 0)} {x['icon']} {html.escape(x['name'])} {html.escape(x['kind'])} {x['exit_kst']} · {pl_usd(x['usd'])}")
        for code, p in (b.get("open") or {}).items():
            L.append(f"   📌 보유 중: {code} {p.get('units') if isinstance(p.get('units'), int) else len(p.get('units', []))}계약 @ {p['entry']:,} ({p['entry_kst']})")
    L.insert(0, f"합계: 이번 주 <b>{pl_usd(wk_all)}</b> · 누적 <b>{pl_usd(tot_all)}</b> <i>(마이크로 기준, 신호 10분 뒤 체결 가정)</i>")
    return L


def trend4h_section(state_path: Path) -> list[str]:
    """🧭 금 + 코인 4시간봉 양방향 모의 기록."""
    if not state_path.exists():
        return []
    from futures_engine import trend4h
    t = trend4h.summary(json.loads(state_path.read_text(encoding="utf-8")))
    if not t:
        return []
    L = ["", "<b>🧭 금+코인 4시간봉 양방향</b> <i>(모의 기록)</i>",
         f"이번 주 {pl_pct(t['week_pct'], 2)} · 누적 {pl_pct(t['total_pct'], 2)} · 가장 크게 준 때 {pct(t['dd_pct'], 2)} <i>({t['since'][:10]}부터)</i>"]
    for a in t["assets"]:
        side = "롱" if a["size_pct"] > 0 else "숏" if a["size_pct"] < 0 else "쉼"
        L.append(f"   {a['icon']} {html.escape(a['name'])}: {side} {abs(a['size_pct']):.0f}% · 누적 {pl_pct(a['pnl_pct'], 2)}")
    return L


def gold_line_section(state_path: Path) -> list[str]:
    """🥇 금 1시간봉 노란선 돌파 (양방향 · 24시간) 모의 기록."""
    if not state_path.exists():
        return []
    from futures_engine import gold_line
    g = gold_line.summary(json.loads(state_path.read_text(encoding="utf-8")))
    if not g:
        return []
    L = ["", "<b>🥇 금 노란선 돌파 (24시간)</b> <i>(모의 기록)</i>",
         f"이번 주 {pl_pct(g['week_pct'], 2)} · 누적 {pl_pct(g['total_pct'], 2)} ({g['n']}건 중 이익 {g['win']}건) <i>({g['since'][:10]}부터)</i>"]
    if g["pos"]:
        L.append(f"   📌 {'매수' if g['pos']['side'] > 0 else '숏'} 중 @ {g['pos']['entry']:,} · 청산 예정 {g['pos']['due_kst']}")
    return L


def oil_daily_section(state_path: Path) -> list[str]:
    """🛢 원유 일봉 매수 · 매도(참고) 모의 기록."""
    if not state_path.exists():
        return []
    from futures_engine import oil_daily
    o = oil_daily.summary(json.loads(state_path.read_text(encoding="utf-8")))
    if not o:
        return []
    L = ["", "<b>🛢 원유 일봉</b> <i>(모의 기록 · 원유 ETF 기준)</i>"]
    for k, nm in (("buy", "🔼 매수"), ("sell", "🔽 매도(참고)")):
        b, p = o[k], o[k]["pos"]
        now = f"보유 {p['bars']}거래일째 {pl_pct(p['pnl_pct'] or 0, 1)}" if p and p["day"] else "신호 나옴" if p else "기다리는 중"
        L.append(f"   {nm}: {now} · 누적 {pl_pct(b['total_pct'], 1)} ({b['n']}건 중 이익 {b['win']}건)")
    return L


def cross_section() -> list[str]:
    """📒 코스피 15>50 돌파 모의 계좌 (지금 알림만 쓰는 계좌와 비교)."""
    from futures_engine import cross_paper
    c = cross_paper.summary(cross_paper.load())
    if not c:
        return []
    L = ["", f"<b>📒 코스피 계좌 비교</b> <i>(모의 · {c['since'][5:]}부터 {c['days']}거래일)</i>"]
    for k, nm in (("now", "지금 알림만"), ("mix", "지금 알림 + 15&gt;50 돌파")):
        a = c[k]
        L.append(f"   {nm}: 이번 주 {pl_pct(a['week_pct'], 1)} · 누적 {pl_pct(a['total_pct'], 1)} · 최대 손실 {a['mdd_pct']:.1f}% · 보유 {a['held']}종목")
    return L


def build(state_path: Path) -> str:
    now = datetime.now(KST)
    wd = "월화수목금토일"[now.weekday()]
    L = [f"📅 <b>주간 성적표</b> {(now - timedelta(days=6)):%m/%d} ~ {now:%m/%d}({wd})", ""]
    L.append("<b>🔄 순환 모의 포트폴리오</b> <i>(후보 규칙 순위 = 규칙 고정 후 성과)</i>")
    L += rotation_section(now)
    L.append("<b>📈 선물 가상 매매</b>")
    L += futures_section(state_path, now)
    L += trend4h_section(state_path)
    L += gold_line_section(state_path)
    L += oil_daily_section(state_path)
    L += cross_section()
    L += ["", f'🔗 <a href="{SITE_URL}">자세히 보기</a>', "<i>※ 모의 투자 기록이며 투자 권유가 아닙니다.</i>"]
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--futures-state", default="futures_out/futures/state.json")
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    if hold() and not a.dry:
        print("밤 0~7시라 보내지 않음 → 월요일 아침 예비 실행 때 보냄")
        return
    text = build(Path(a.futures_state))
    token, chat = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip(), os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    if a.dry or not token or not chat:
        print(text)
        return
    r = httpx.post(f"https://api.telegram.org/bot{token}/sendMessage",
                   json=dict(chat_id=chat, text=text, parse_mode="HTML", disable_web_page_preview=True), timeout=20).json()
    print("보냄" if r.get("ok") else f"실패: {r.get('description')}")


if __name__ == "__main__":
    main()
