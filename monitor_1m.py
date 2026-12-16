#!/usr/bin/env python3
"""⚡ 1분 감시기 — 맥에서 직접 켤 때만 동작 (시작: '1분감시_시작.command' 더블클릭 · 끝: 창 닫기 또는 Ctrl+C).

점검 주기: 평소 10분마다 · '매수 임박'·진입 타이밍 감시 중·내 포지션이 손절/매도선 가까이면 1분마다
1. 빠른 신호: 매 정시 직후(1시간봉 마감 뒤 2분) 선물 전략을 바로 계산 → 새 신호를 몇 분 안에 텔레그램으로 (일봉 전략도 일봉 마감 때 잡힘)
2. 진입 타이밍: 매수 신호 뒤 1분마다 가격 확인 → 눌림 매수 참고가에 닿으면 '🎯 사기 좋은 가격', 많이 오르면 '⚠️ 추격 매수 주의' (한 번씩)
3. 내 포지션: 텔레그램으로 등록한 선물 포지션의 내 손절·전략 매도선·이익 실현선을 1분마다 확인 → 닿으면 바로 알림 (한 번씩)

- 깃허브 정기 알림(30분마다)은 그대로 — 같은 신호가 뒤에 한 번 더 올 수 있음 (맥 알림엔 '⚡맥' 표시)
- 텔레그램 명령(/보유 등)은 읽지 않음 (깃허브 실행이 처리) · 보내기만 함
- 봇 정보: 처음 켤 때 토큰만 붙여넣기 (깃허브 Secrets는 다시 읽을 수 없게 되어 있음) → 채팅 ID는 깃허브 실행이 암호화해 둔 값을 자동으로 풀어 씀
  → data/telegram_local.json (git에 안 올라감, 이 사용자만 읽기 가능)
"""

from __future__ import annotations

import getpass
import html
import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import yfinance as yf

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import futures_engine.engine as E  # noqa: E402
from futures_engine.extras import decrypt, position_analysis, position_line  # noqa: E402
from futures_alert import KIND_ICON, STRAT_SUFFIX, fmt_event  # noqa: E402
from futures_engine import paper  # noqa: E402

KST = timezone(timedelta(hours=9))
CFG = ROOT / "data" / "telegram_local.json"
STATE = ROOT / "data" / "monitor_state.json"
OUT = ROOT / "futures_out" / "futures"
SPEC = {s["symbol"]: s for s in E.FUTURES}
WATCH_HOURS = {"daily": 24, "hourly": 3}     # 매수 신호 뒤 진입 타이밍을 지켜보는 시간


def log(msg: str) -> None:
    print(f"[{datetime.now(KST):%m-%d %H:%M:%S}] {msg}", flush=True)


def load_cfg() -> dict:
    if CFG.exists():
        return json.loads(CFG.read_text())
    print("\n처음 한 번만: 텔레그램 봇 토큰을 붙여넣어 주세요 (깃허브 Secrets의 TELEGRAM_BOT_TOKEN과 같은 값 · BotFather에서 다시 볼 수 있음).")
    while True:
        token = getpass.getpass("  봇 토큰 (붙여넣어도 화면에 안 보임): ").strip()
        me = httpx.get(f"https://api.telegram.org/bot{token}/getMe", timeout=15).json() if token else {}
        if me.get("ok"):
            print(f"  ✅ 봇 확인: @{me['result'].get('username')}")
            break
        print("  ❌ 토큰이 맞지 않아요. 다시 붙여넣어 주세요.")
    chat = ""
    st = refresh_store()
    if st.get("chat_enc"):
        chat = str((decrypt(st["chat_enc"], token) or {}).get("chat", ""))
    if chat:
        print("  ✅ 채팅 ID는 깃허브 실행이 저장해 둔 값을 자동으로 가져왔어요.")
    else:
        chat = input("  채팅 ID (아직 자동으로 못 찾았어요 — 깃허브 Secrets의 TELEGRAM_CHAT_ID 값): ").strip()
    CFG.parent.mkdir(exist_ok=True)
    CFG.write_text(json.dumps({"token": token, "chat": chat}))
    os.chmod(CFG, 0o600)
    print(f"  저장했습니다 → {CFG} (git에 올라가지 않음)\n")
    return {"token": token, "chat": chat}


def send(cfg: dict, text: str, buttons: list | None = None) -> None:
    body = dict(chat_id=cfg["chat"], text=text, parse_mode="HTML", disable_web_page_preview=True)
    if buttons:
        body["reply_markup"] = {"inline_keyboard": buttons}
    try:
        r = httpx.post(f"https://api.telegram.org/bot{cfg['token']}/sendMessage", json=body, timeout=15).json()
        if not r.get("ok"):
            log(f"텔레그램 실패: {r.get('description')}")
    except Exception as exc:  # noqa: BLE001
        log(f"텔레그램 오류: {exc}")


def refresh_store() -> dict:
    """깃허브 실행이 쌓은 선물 자료·상태(futures-data 브랜치)를 받아 옴 → 월물 보정 기록·내 포지션(암호화)."""
    OUT.parent.mkdir(parents=True, exist_ok=True)
    try:
        subprocess.run(["git", "fetch", "-q", "--depth=1", "origin", "futures-data"], cwd=ROOT, check=True, timeout=60)
        p1 = subprocess.Popen(["git", "archive", "FETCH_HEAD"], cwd=ROOT, stdout=subprocess.PIPE)
        subprocess.run(["tar", "-x", "-C", str(OUT.parent)], stdin=p1.stdout, check=True, timeout=120)
        p1.wait()
    except Exception as exc:  # noqa: BLE001
        log(f"선물 자료 받기 실패 (지난 자료로 계속): {exc}")
    sp = OUT / "state.json"
    return json.loads(sp.read_text()) if sp.exists() else {}


def last_prices() -> dict:
    """1분봉 마지막 완성 봉의 종가·고가·저가."""
    out = {}
    try:
        d = yf.download(list(SPEC), period="1d", interval="1m", progress=False, auto_adjust=False, group_by="ticker", threads=False)
        for sym in SPEC:
            x = d[sym].dropna()
            if len(x) >= 2:
                b = x.iloc[-2]                     # 마지막 봉은 진행 중일 수 있어 그 앞 봉
                out[sym] = dict(close=float(b["Close"]), high=float(b["High"]), low=float(b["Low"]), live=float(x["Close"].iloc[-1]))
    except Exception as exc:  # noqa: BLE001
        log(f"1분 가격 받기 실패: {exc}")
    return out


def strategy_scan(st: dict, rolls_all: dict) -> tuple[list, list]:
    """선물 전략 전부 다시 계산 → (요약들, 새 신호들)."""
    summaries, new = [], []
    seen = st.setdefault("seen", {})
    first = not seen
    for spec in E.FUTURES:
        try:
            summ, _charts, _rolls, events = E.analyze_symbol(spec, OUT / "store", rolls_all.get(spec["symbol"], []))
        except Exception as exc:  # noqa: BLE001
            log(f"{spec['name']} 계산 실패: {exc}")
            continue
        for k in [k for k in summ if k.startswith("_")]:
            summ.pop(k)
        summaries.append(summ)
        for e in events:
            if not e.get("strategy") and spec["symbol"] not in E.SLOPE_ALERT_SYMBOLS:
                continue
            key = spec["symbol"] + STRAT_SUFFIX.get(e.get("strategy") or "", "")
            prev = int(seen.get(key, 0))
            if first or prev == 0:
                seen[key] = max(prev, e["ts"])
                continue
            if e["ts"] > prev:
                new.append((summ, e))
        for e in events:
            key = spec["symbol"] + STRAT_SUFFIX.get(e.get("strategy") or "", "")
            if key in seen:
                seen[key] = max(int(seen[key]), e["ts"])
    return summaries, new


def is_hot(summaries: list, watches: list, positions: dict, px: dict) -> tuple[bool, str]:
    """1분 점검이 필요한 상태인지: 매수 임박(최근 봉) · 진입 타이밍 감시 중 · 내 포지션이 손절/매도선 0.5ATR 안."""
    now = time.time()
    for s in summaries:
        evs = list(s.get("recent_events") or [])
        for k in ("ladder", "reclaim", "short", "breakout", "reversal", "dip", "tl_hour", "tl_day"):
            evs += list((s.get(k) or {}).get("recent_events") or [])
        latest: dict = {}
        for e in sorted(evs, key=lambda x: x["ts"]):
            latest[e["kind"].split("_")[0] if "_" in e["kind"][:2] else "X"] = e
        for e in latest.values():
            win = 30 * 3600 if e.get("daily") else 2 * 3600
            if e["kind"].endswith("BUY_NEAR") and now - e["ts"] < win:
                return True, f"{s['name']} 매수 임박"
    if watches:
        return True, f"진입 타이밍 감시 {len(watches)}건"
    for code, pos in positions.items():
        spec = next((x for x in E.FUTURES if x["code"] == code), None)
        s = next((x for x in summaries if x.get("code") == code), None)
        if not spec or not s or spec["symbol"] not in px:
            continue
        price, atr = px[spec["symbol"]]["close"], s.get("atr") or 0
        levels = [pos.get("stop")]
        sid = {"L": "ladder", "R": "reclaim", "S": "short", "B": "breakout", "V": "reversal", "P": "dip", "Y": "tl_hour", "Z": "tl_day"}.get(pos.get("strategy") or "")
        if sid:
            levels.append(((s.get(sid) or {}).get("state") or {}).get("line"))
        for lv in levels:
            if lv and atr and abs(price - lv) <= 0.5 * atr:
                return True, f"{s['name']} 내 포지션이 손절/매도선 가까이"
    return False, ""


def main() -> None:
    cfg = load_cfg()
    st = json.loads(STATE.read_text()) if STATE.exists() else {}
    stopping = {"v": False}

    def _stop(*_):
        stopping["v"] = True
    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGHUP, _stop)

    send(cfg, "🟢 <b>⚡맥 1분 감시 시작</b>\n선물 신호는 1시간봉 마감 1~2분 안에, 진입 타이밍·내 포지션은 1분마다 확인합니다.\n(맥을 끄거나 감시 창을 닫으면 멈춤 · 깃허브 정기 알림은 그대로)")
    log("1분 감시 시작 — 멈추려면 이 창을 닫거나 Ctrl+C")
    gh = refresh_store()
    positions = decrypt(gh.get("positions_enc", ""), cfg["token"]) if gh.get("positions_enc") else {}
    summaries: list = []
    last_scan_hour = None
    watches = st.setdefault("watches", [])        # 진입 타이밍 감시
    fired = st.setdefault("fired", {})            # 이미 보낸 실시간 알림 (한 번씩)
    while not stopping["v"]:
        now = datetime.now(KST)
        hour_key = now.strftime("%Y%m%d%H")
        # 1) 정시 2분 뒤 (또는 처음) 전략 계산
        if last_scan_hour != hour_key and (now.minute >= 2 or last_scan_hour is None):
            if True:   # 맥이 잠깐 멈췄다 깨어나 늦어져도 그 시간 계산은 함
                gh = refresh_store()
                positions = decrypt(gh.get("positions_enc", ""), cfg["token"]) if gh.get("positions_enc") else {}
                summaries, new = strategy_scan(st, gh.get("rolls", {}))
                log(f"전략 계산 완료 · 새 신호 {len(new)}건 · 내 포지션 {len(positions)}개")
                if new:
                    lines, buttons = [], []
                    for s, e in new:
                        lines.append(fmt_event(s, e, positions, []))
                        if e["kind"] in paper.BUY_KINDS or e["kind"].endswith("BUY"):
                            daily = bool(e.get("daily"))
                            atr = e.get("atr") or s.get("atr")
                            ref = e["price"]
                            level = e.get("pullback") or (ref - 0.25 * atr if atr else None)
                            watches.append(dict(sym=s["symbol"], name=s["name"], icon=s["icon"], kind=e["kind"], ref=ref, atr=atr, level=level,
                                                until=time.time() + WATCH_HOURS["daily" if daily else "hourly"] * 3600, low_sent=False, high_sent=False))
                    send(cfg, "⚡맥 <b>선물 알림 (빠른 알림)</b>\n\n" + "\n\n".join(lines) + "\n\n<i>※ 깃허브 정기 알림이 30분쯤 뒤 한 번 더 올 수 있어요 ('샀어요' 버튼은 정기 알림 것을 눌러 주세요)</i>")
                last_scan_hour = hour_key
        # 2) 1분 가격 확인
        px = last_prices()
        by_sym = {s["symbol"]: s for s in summaries}
        for w in list(watches):
            if time.time() > w["until"]:
                watches.remove(w); continue
            p = px.get(w["sym"])
            if not p or not w.get("atr"):
                continue
            if not w["low_sent"] and w["level"] and p["low"] <= w["level"]:
                send(cfg, f"🎯 ⚡맥 <b>진입 타이밍</b> · {w['icon']} {html.escape(w['name'])} ({KIND_ICON.get(w['kind'], w['kind'])})\n"
                          f"   1분봉 저가 {p['low']:,.2f} ≤ 눌림 매수 참고가 {w['level']:,.2f} (신호 기준가 {w['ref']:,.2f}) → 지금 사기 좋은 가격대")
                w["low_sent"] = True
            if not w["high_sent"] and p["close"] >= w["ref"] + 1.0 * w["atr"]:
                send(cfg, f"⚠️ ⚡맥 <b>추격 매수 주의</b> · {w['icon']} {html.escape(w['name'])}\n"
                          f"   지금 {p['close']:,.2f} = 신호 기준가 {w['ref']:,.2f}보다 1 ATR 넘게 오름 → 따라 사기보다 눌림을 기다리는 편이 유리")
                w["high_sent"] = True
        # 주요 추세선(노란 선): 1시간봉 마감 전이라도 가격이 선을 넘으면 미리 한 번 알림
        for s in summaries:
            mt = ((s.get("majortl") or {}).get("state")) or {}
            p = px.get(s["symbol"])
            if not p:
                continue
            hrs = (time.time() - mt.get("last_ts", time.time())) / 3600
            for key, above, nm in (("down", True, "하락 추세선 위로"), ("up", False, "상승 추세선 아래로")):
                ln = mt.get(key)
                if not ln or ln.get("touches", 0) < 3:
                    continue
                lv = ln["now"] + ln["slope"] * max(0.0, hrs - 1)
                crossed = p["close"] > lv if above else p["close"] < lv
                fk = f"mtl|{s['symbol']}|{key}|{ln['anchor_ts']}"
                if crossed and not fired.get(fk):
                    send(cfg, f"📐 ⚡맥 <b>주요 {nm} 넘어감 (마감 전)</b> · {s['icon']} {html.escape(s['name'])} 지금 {p['close']:,} vs 선 {lv:,.2f} (닿음 {ln['touches']}번)\n"
                              f"   1시간봉 종가가 이대로 마감하면 {'돌파' if above else '이탈'} 확정 알림이 와요")
                    fired[fk] = int(time.time())
        for code, pos in positions.items():
            spec = next((s for s in E.FUTURES if s["code"] == code), None)
            if not spec or spec["symbol"] not in px:
                continue
            p = px[spec["symbol"]]
            s = dict(by_sym.get(spec["symbol"], {}), price=p["close"], tick=spec["tick"], micro_tick_value=spec["micro_tick_value"],
                     tick_value=spec["tick_value"], micro=spec["micro"], code=code)
            short = pos.get("side") == "short"
            checks = []
            if pos.get("stop"):
                hit = p["high"] >= pos["stop"] if short else p["low"] <= pos["stop"]
                checks.append(("stop", hit, f"⛔ ⚡맥 <b>내 손절가 도달</b> · {spec['icon']} {spec['name']} 1분봉 {'고가' if short else '저가'} {p['high'] if short else p['low']:,} {'≥' if short else '≤'} 내 손절 {pos['stop']:,}"))
            sid = pos.get("strategy")
            info_key = {"L": "ladder", "R": "reclaim", "S": "short", "B": "breakout", "V": "reversal", "P": "dip", "Y": "tl_hour", "Z": "tl_day"}.get(sid or "")
            stt = (s.get(info_key) or {}).get("state", {}) if info_key else {}
            line = stt.get("line")
            if line and "보유" in str(stt.get("status")):
                if stt.get("take_profit"):
                    checks.append(("tp", p["high"] >= line, f"💰 ⚡맥 <b>이익 실현선 도달</b> · {spec['icon']} {spec['name']} 1분봉 고가 {p['high']:,} ≥ 5일선 {line:,} — 일봉 종가가 위로 마감하면 매도 신호"))
                else:
                    hit = p["close"] > line if short else p["close"] < line
                    checks.append(("line", hit, f"🚨 ⚡맥 <b>전략 매도선 아래로 내려옴</b> · {spec['icon']} {spec['name']} 지금 {p['close']:,} vs 매도선 {line:,}\n"
                                               f"   (아직 신호 아님 — {'일봉' if info_key in ('breakout', 'reversal', 'dip', 'tl_day') else '1시간봉'} 종가가 이대로 마감하면 매도 신호)"))
            for tag, hit, msg in checks:
                k = f"{code}|{tag}|{pos.get('entry')}|{pos.get('qty')}"
                if hit and not fired.get(k):
                    an = position_analysis(s, pos)
                    send(cfg, msg + "\n   " + position_line(s, pos) + (("\n   " + an) if an else ""))
                    fired[k] = int(time.time())
                elif not hit and fired.get(k) and time.time() - fired[k] > 3600:
                    fired.pop(k)                    # 한 시간 넘게 벗어나 있으면 다시 알릴 수 있게
        STATE.write_text(json.dumps(st, ensure_ascii=False))
        # 다음 점검: 긴장 상태면 1분, 아니면 10분 (단, 정시 2분 뒤 전략 계산은 놓치지 않게)
        hot, why = is_hot(summaries, watches, positions, px)
        st["mode"] = "1분" if hot else "10분"
        wait = 65 - datetime.now().second if hot else 600
        nxt_scan = (datetime.now(KST).replace(minute=2, second=5, microsecond=0) + timedelta(hours=1))
        wait = max(5, min(wait, (nxt_scan - datetime.now(KST)).total_seconds()))
        log(f"{'🔥 1분 점검' if hot else '😌 10분 점검'}{' — ' + why if why else ''} · 다음 {int(wait)}초 뒤")
        slept = 0
        while slept < wait and not stopping["v"]:
            time.sleep(min(5, wait - slept)); slept += 5
    send(cfg, "⏹ <b>⚡맥 1분 감시 종료</b> — 다시 켜려면 '1분감시_시작.command'를 더블클릭")
    STATE.write_text(json.dumps(st, ensure_ascii=False))
    log("종료")


if __name__ == "__main__":
    main()
