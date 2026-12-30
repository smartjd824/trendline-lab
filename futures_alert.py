"""선물 1시간봉 매수·매도 알림 (깃허브 액션 매시간 실행).

- 한국 시간 00:00~07:00 은 알림을 보내지 않고 모아 두었다가 07시 이후 첫 실행에 '밤사이 신호'로 보냄
- 웹사이트 버튼 → 텔레그램 봇 명령으로 야간 제한 해제/복구
    /start night_on      : 야간 제한 해제 (계속)
    /start night_tonight : 오늘 밤만 해제 (다음 07시까지)
    /start night_off     : 야간 제한 다시 켜기
- 알림은 매수 임박·매수 신호·매도 임박·매도 신호(손절 포함) 때만 (매일 요약 없음, 수동 실행 시 --force-summary 로만)
- 결과 파일: <out>/latest.json, <out>/chart_<종목>.json, <out>/state.json, <out>/store/ (시세·월물 보관)

실행: python futures_alert.py --out futures_out/futures [--dry-run] [--force-summary]
"""

from __future__ import annotations

from signfmt import mark
import argparse
import html
import json
import os
import re
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx

from futures_engine.engine import FUTURES, SLOPE_ALERT_SYMBOLS, analyze_symbol
from futures_engine import key_notice, paper
from futures_engine.extras import (STRAT_INFO, decrypt, encrypt, fetch_calendar, fmt_event_time, parse_position_cmd, parse_stock_cmd,
                                   position_analysis, position_line, resolve_stock, strat_of_kind, upcoming)

LIVE_SINCE_DEFAULT = int(datetime(2026, 11, 28, 13, 47, tzinfo=timezone(timedelta(hours=9))).timestamp())  # 실제 운영 시작
HELP = ("🤖 <b>선물 봇 명령</b>\n"
        "/현황 — 지금 3종목 상태\n"
        "/보유 NQ 26800.25 2 마이크로 26500 반전 — 내 포지션 등록 (종목 가격 계약수 [마이크로|표준] [내 손절] [전략: 기울기·사다리·회복·숏·돌파·반전])\n"
        "✅ 매수 알림 밑 '샀어요' 버튼을 누르면 그 전략 기준으로 자동 등록 (가격은 알림 기준가 — 다르면 /보유로 고치기)\n"
        "/정리 NQ — 내 포지션 등록 해제\n"
        "/주식보유 삼성전자 71000 10 65000 — 주식·코인 보유 등록 (이름 또는 코드 · 평균가 · 수량 · [내 손절]) → 아침·오후 리포트에서 평가\n"
        "/주식정리 삼성전자 — 주식 보유 해제 · /주식목록 — 등록한 주식 보기\n"
        "/야간해제 · /오늘밤 · /야간제한 — 00~07시 알림 설정\n"
        "/키날짜 — 예약 사이트 키가 끝나는 날 보기 · /키교체 — 새 키를 넣은 뒤 날짜 다시 맞추기\n"
        "※ 명령은 매시간 7분 전후 실행 때 처리되어 답장까지 최대 1시간 걸립니다.")

KST = timezone(timedelta(hours=9))
QUIET_START, QUIET_END = 0, 7
SITE_URL = os.environ.get("SITE_URL", "https://smartjd824.github.io/trendline-lab/")
KIND_ICON = {"BUY": "🟢 매수 신호", "BUY_NEAR": "🟩 매수 임박", "HALF": "🟡 절반 매도 신호", "SELL_ALL": "🟡 전부 매도 신호",
             "SELL_NEAR": "🟧 매도 임박", "SELL_REST": "🔴 나머지 매도 신호", "REST_NEAR": "🟥 나머지 매도 임박", "STOP": "⛔ 손절 (매도)",
             "L_BUY_NEAR": "🪜🟩 사다리 매수 임박", "L_BUY": "🪜🟢 사다리 매수 신호", "L_SELL_NEAR": "🪜🟧 사다리 매도 임박",
             "L_SELL": "🪜🔴 사다리 매도 신호", "L_STOP": "🪜⛔ 사다리 비상 손절",
             "R_BUY_NEAR": "🔄🟩 120선 회복 매수 임박", "R_BUY": "🔄🟢 120선 회복 매수 신호", "R_SELL_NEAR": "🔄🟧 120선 회복 매도 임박",
             "R_SELL": "🔄🔴 120선 회복 매도 신호", "R_STOP": "🔄⛔ 120선 회복 비상 손절",
             "S_SHORT_NEAR": "🔻🟧 숏(매도 진입) 임박", "S_SHORT": "🔻🔴 숏(매도 진입) 신호", "S_COVER_NEAR": "🔻🟩 숏 되사기 임박",
             "S_COVER": "🔻🟢 숏 되사기(청산) 신호", "S_STOP": "🔻⛔ 숏 손절",
             "B_BUY_NEAR": "📈🟩 일봉 돌파 매수 임박", "B_BUY": "📈🟢 일봉 돌파 매수 신호", "B_SELL_NEAR": "📈🟧 일봉 돌파 매도 임박",
             "B_SELL": "📈🔴 일봉 돌파 전부 매도 신호", "B_STOP": "📈⛔ 일봉 돌파 손절",
             "B_HALF": "📈🟡 일봉 돌파 절반 매도 (50일선)", "B_HALF_TL": "📈🟡 일봉 돌파 절반 매도 (추세선)",
             "B_SELL_REST": "📈🔴 일봉 돌파 나머지 매도 (추세선)", "B_ADD": "📈➕ 일봉 돌파 추가 매수 (피라미딩)", "V_ADD": "🔁➕ 초기 반전 추가 매수 (피라미딩)", "B_REST_NEAR": "📈🟥 일봉 돌파 추세선 매도 임박",
             "V_BUY_NEAR": "🔁🟩 초기 반전 매수 임박", "V_BUY": "🔁🟢 초기 반전 매수 신호", "V_SELL_NEAR": "🔁🟧 초기 반전 매도 임박",
             "V_SELL": "🔁🔴 초기 반전 매도 신호", "V_STOP": "🔁⛔ 초기 반전 비상 손절",
             "P_BUY_NEAR": "🎯🟩 눌림 반등 매수 임박", "P_BUY": "🎯🟢 눌림 반등 매수 신호", "P_SELL": "🎯🔴 눌림 반등 매도 신호", "P_STOP": "🎯⛔ 눌림 반등 비상 손절",
             "M_UP": "📐🟢 주요 하락 추세선 돌파", "M_DN": "📐🔴 주요 상승 추세선 이탈",
             "Y_BUY": "📐⭐🟢 추세선 돌파 매수 신호 (1시간봉 상급)", "Y_SELL": "📐🔴 추세선 돌파 전략 매도", "Y_STOP": "📐⛔ 추세선 돌파 전략 손절",
             "Y_SELL_NEAR": "📐🟧 추세선 돌파 전략 매도 임박",
             "Z_BUY": "📐🟢 일봉 추세선 돌파 매수 신호", "Z_SELL": "📐🔴 일봉 추세선 돌파 매도", "Z_STOP": "📐⛔ 일봉 추세선 돌파 손절",
             "Z_SELL_NEAR": "📐🟧 일봉 추세선 돌파 매도 임박",
             "C_BUY": "🪙📐🟢 코인 노란 선 돌파 매수", "C_SELL": "🪙🔴 코인 노란 선 전략 매도", "C_STOP": "🪙⛔ 코인 노란 선 전략 손절",
             "C_SELL_NEAR": "🪙🟧 코인 노란 선 전략 매도 임박", "C_PART": "🪙🟡 코인 노란 선 1/3 이익 실현 (손절 본전으로)",
             "G_BUY": "📊🟢 코인 정배열 매수 (4시간봉)", "G_SELL": "📊🔴 코인 정배열 전략 매도", "G_STOP": "📊⛔ 코인 정배열 전략 손절",
             "G_SELL_NEAR": "📊🟧 코인 정배열 전략 매도 임박", "G_PART": "📊🟡 코인 정배열 1/3 이익 실현 (손절 본전으로)",
             "K_BUY": "📈📐🟢 주식 노란 선 돌파 매수 (1시간봉)", "K_SELL": "📈🔴 주식 노란 선 전략 매도", "K_STOP": "📈⛔ 주식 노란 선 전략 손절",
             "K_SELL_NEAR": "📈🟧 주식 노란 선 전략 매도 임박",
             "Q_BUY": "🚀🟢 코스닥 강한 돌파 매수 (일봉)", "Q_SELL": "🚀🔴 코스닥 강한 돌파 매도", "Q_STOP": "🚀⛔ 코스닥 강한 돌파 손절",
             "Q_SELL_NEAR": "🚀🟧 코스닥 강한 돌파 매도 임박",
             "H_BUY": "🚀🟡 안랩형 매수 (코스닥 · 참고)", "H_CONFIRM": "🚀⭐ 안랩형 — 노란 선도 돌파", "H_SELL": "🚀🔴 안랩형 매도",
             "H_STOP": "🚀⛔ 안랩형 손절", "H_SELL_NEAR": "🚀🟧 안랩형 매도 임박",
             "T_NEAR": "🌊 큰 추세 시작 임박 (참고)", "T_START": "🌊🚀 큰 추세 시작 가능 (참고)", "T_END": "🌊🏁 큰 추세 끝 (참고)"}
# 알림에서 끈 전략 (가상 매매·운영 기록은 계속) — 2026-12-23 정리: 근거 약함·참고용·다른 전략과 겹침
#   기울기(앞글자 없음) · 🔻 숏(S_) · 📐 주요 노란 선 참고(M_) · 🌊 큰 추세 참고(T_) — 내가 산 전략의 신호는 그대로 보냄
MUTED_PREFIX = ("S_", "M_", "T_")
# 종목별로 끈 알림 (전략 앞글자, 종목) — 2026-12-29 전체 다시 시험 (research_fut_audit3 · 3b): 큰 거래 2개를 빼면 손해이거나 거래가 너무 적거나, 다른 전략과 겹침
#   120선 회복 나스닥·원유, 일봉 추세선 원유, 1시간봉 추세선 나스닥(큰 거래 2개를 빼면 손해, 원유는 빼도 +0.4R라 남김) / 금 사다리는 금 120선 회복과 달마다 거의 같이 움직임(0.88)
MUTED_PAIRS = {("R", "NQ"), ("R", "CL"), ("Z", "CL"), ("Y", "NQ"), ("L", "GC")}
# 큰 흐름 하락(일봉 50일선 < 200일선)이면 매수 알림을 '참고 한 줄'로만 (25년 시험: 하락 흐름에선 쉬는 편이 나음)
QUIET_BUY_IN_DOWN = ("R_BUY", "R_BUY_NEAR", "B_BUY", "B_BUY_NEAR", "B_ADD", "L_BUY", "L_BUY_NEAR")


# 📐 주식 노란 선: 코스피 ⭐·⭐⭐만 알림 (2026-12-29 다시 검증: 나머지는 시장 평균과 차이가 거의 없음 — research_recheck)
#   매수·매도 모두 같은 기준. 가상 매매·사이트 기록은 모두 계속


def is_muted(e: dict, s: dict, positions: dict) -> bool:
    k = e["kind"]
    if k.startswith("K_"):
        return not e.get("star")
    off = k.startswith(MUTED_PREFIX) or not (len(k) > 1 and k[1] == "_") or (k[0], s.get("code")) in MUTED_PAIRS
    if not off:
        return False
    pos = (positions or {}).get(s.get("code"))
    return not (pos and pos.get("strategy") and strat_of_kind(k) == pos["strategy"])


def is_quiet_buy(e: dict, s: dict) -> bool:
    return e["kind"] in QUIET_BUY_IN_DOWN and (s.get("regime") or {}).get("up") is False


# 🚀 코스닥 강한 돌파 · 안랩형 — 2026-12-24 끔: 그 당시 거래대금 상위 300으로 다시 시험하니 효과 없음 (research_kosdaq300 · research_kosdaq_fail)
KOSDAQ_ALERTS = False
RECENT_SEC = 3 * 86400    # 주식·코인: 최근 3일 안 신호만 새 신호로 (시세 받는 기간이 바뀌어 옛 신호가 새로 잡히는 것 막기)
STRAT_SUFFIX = {"사다리": "|ladder", "120회복": "|reclaim", "숏": "|short", "돌파": "|breakout", "큰추세": "|bigtrend", "반전": "|reversal", "반등": "|dip", "주요추세선": "|majortl", "추세선1h": "|tlh", "추세선일봉": "|tld", "코인추세선": "|coin", "주식추세선": "|stocktl", "코인정배열": "|coinma", "코스닥돌파": "|kosdaq", "안랩형": "|kosdaq"}


def tg(method: str, token: str, **params):
    try:
        r = httpx.post(f"https://api.telegram.org/bot{token}/{method}", json=params, timeout=15)
        return r.json()
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "description": str(exc)}


def send(token: str, chat: str, text, dry: bool) -> bool:
    """text: 문자열 또는 (문자열, 버튼 줄 목록)."""
    buttons = None
    if isinstance(text, tuple):
        text, buttons = text
    if dry or not token or not chat:
        print("----- (보내지 않음) -----\n" + text + (f"\n[버튼] {[b[0]['text'] for b in buttons]}" if buttons else ""))
        return True
    extra = {"reply_markup": {"inline_keyboard": buttons}} if buttons else {}
    res = tg("sendMessage", token, chat_id=chat, text=text, parse_mode="HTML", disable_web_page_preview=True, **extra)
    if not res.get("ok") and "parse entities" in str(res.get("description", "")):
        # 문구 속 꺾쇠(<) 등으로 HTML 해석이 실패하면 서식을 빼고 글자만 다시 보냄 (알림이 통째로 막히지 않게)
        print("텔레그램 서식 실패 → 글자만 다시 보냄:", res.get("description"))
        plain = html.unescape(re.sub(r"</?(b|i|u|s|code|pre|a)( [^>]*)?>", "", text))
        res = tg("sendMessage", token, chat_id=chat, text=plain, disable_web_page_preview=True, **extra)
    if not res.get("ok"):
        print("텔레그램 실패:", res.get("description"))
    return bool(res.get("ok"))


def read_commands(token: str, chat: str, state: dict, now: datetime) -> list[str]:
    """봇에 온 야간 알림 명령 처리. 처리한 내용(답장용 문구) 목록을 돌려줌."""
    if not token or not chat:
        return []
    res = tg("getUpdates", token, offset=int(state.get("tg_offset", 0)) + 1, timeout=0, allowed_updates=["message", "callback_query"])
    if not res.get("ok"):
        print("명령 읽기 실패:", res.get("description"))
        return []
    done = []
    for up in res.get("result", []):
        state["tg_offset"] = max(int(state.get("tg_offset", 0)), int(up["update_id"]))
        cq = up.get("callback_query")
        if cq:
            if str(((cq.get("message") or {}).get("chat") or {}).get("id")) != str(chat).strip():
                continue
            done += handle_buy_button(token, state, cq)
            continue
        msg = up.get("message") or {}
        if str((msg.get("chat") or {}).get("id")) != str(chat).strip():
            continue   # 내 대화방에서 온 명령만
        text = (msg.get("text") or "").strip()
        cmd = text.replace("/start", "").replace("/", "").strip()
        cmd = cmd.lower() if cmd.isascii() else cmd
        if cmd in ("현황", "status", "state"):
            state["_want_status"] = True
            continue
        if cmd in ("도움", "help", "명령"):
            done.append(HELP)
            continue
        kc = key_notice.command(state, cmd, now.date())
        if kc:
            done.append(kc)
            continue
        sc = parse_stock_cmd(cmd)
        if sc:
            done.append(handle_stock_cmd(token, state, sc))
            continue
        pc = parse_position_cmd(cmd)
        if pc:
            code, pos = pc
            code = code.upper()
            positions = decrypt(state.get("positions_enc", ""), token) if state.get("positions_enc") else {}
            if pos is None:
                positions.pop(code, None)
                done.append(f"🗑 {code} 내 포지션 등록을 지웠습니다.")
            else:
                positions[code] = pos
                done.append(f"💼 {code} 내 포지션 등록: {pos['entry']:,} · {pos['qty']}계약({'마이크로' if pos['size'] == 'micro' else '표준'})"
                            + (f" · 내 손절 {pos['stop']:,}" if pos.get("stop") else "")
                            + (f" · 기준 전략 {STRAT_INFO[pos['strategy']]['name']}" if pos.get("strategy") else " · 전략 지정 없음(모든 전략 신호에 손익 표시)")
                            + "\n신호가 나오면 내 손익과 함께 알려 드립니다.")
            state["positions_enc"] = encrypt(positions, token)
            continue
        if cmd in ("night_on", "야간해제"):
            state["night"] = {"mode": "always"}
            done.append("🌙 야간 알림 제한을 <b>해제</b>했습니다. 이제 밤에도 선물 신호가 바로 옵니다.")
        elif cmd in ("night_tonight", "오늘밤"):
            until = (now + timedelta(days=1 if now.hour >= QUIET_END else 0)).replace(hour=QUIET_END, minute=0, second=0, microsecond=0)
            state["night"] = {"mode": "tonight", "until": until.isoformat()}
            done.append(f"🌙 <b>오늘 밤만</b> 야간 알림 제한을 풀었습니다 ({until:%m-%d %H:%M}까지).")
        elif cmd in ("night_off", "야간제한"):
            state["night"] = {"mode": "quiet"}
            done.append("😴 야간 알림 제한을 다시 켰습니다. 00~07시 신호는 아침에 모아서 보냅니다.")
    return done


def handle_buy_button(token: str, state: dict, cq: dict) -> list[str]:
    """'✅ 샀어요' 버튼: buy|종목|전략|가격 → 그 전략 기준 내 포지션 등록."""
    data = (cq.get("data") or "").split("|")
    tg("answerCallbackQuery", token, callback_query_id=cq.get("id"), text="등록 요청을 받았어요. 다음 실행(최대 30분) 때 확인 메시지를 보내요.")
    if len(data) != 4 or data[0] not in ("buy", "add") or data[2] not in STRAT_INFO:
        return []
    code, sid = data[1].upper(), data[2]
    try:
        price = float(data[3])
    except ValueError:
        return []
    positions = decrypt(state.get("positions_enc", ""), token) if state.get("positions_enc") else {}
    old = positions.get(code)
    if data[0] == "add" and old:
        q = old["qty"] + 1
        old["entry"] = round((old["entry"] * old["qty"] + price) / q, 4)
        old["qty"] = q
        old["strategy"] = old.get("strategy") or sid
        positions[code] = old
        state["positions_enc"] = encrypt(positions, token)
        return [f"➕ <b>{code} 추가 매수 반영</b> · 이제 {q}계약 · 평균 매수가 {old['entry']:,} (알림 기준가로 계산)\n실제 가격이 다르면 /보유 로 고쳐 주세요."]
    pos = dict(entry=price, qty=STRAT_INFO[sid]["qty"] if data[0] == "buy" else 1, size="micro", stop=None, since=datetime.now(KST).strftime("%m-%d %H:%M"),
               strategy=sid, side="short" if sid == "S" else "long")
    positions[code] = pos
    state["positions_enc"] = encrypt(positions, token)
    return [f"💼 <b>{code} 내 포지션 등록</b> ({STRAT_INFO[sid]['name']} 기준) · 마이크로 {pos['qty']}계약 @ {price:,} (알림 기준가)\n"
            f"이제 이 전략의 매도 신호가 나오면 🚨 표시와 함께 내 손익·매도선까지 거리를 알려 드려요.\n"
            f"실제 체결가가 다르면: /보유 {code} 실제가격 {pos['qty']} 마이크로 [내손절] {STRAT_INFO[sid]['words'][0]} · 팔았으면: /정리 {code}"]


def handle_stock_cmd(token: str, state: dict, sc: tuple) -> str:
    """주식·코인 보유 등록 — 암호화해서 상태에 저장, 아침·오후 리포트(telegram_brief)가 읽어서 평가."""
    from config import ASSET_MAP
    stocks = decrypt(state.get("stocks_enc", ""), token) if state.get("stocks_enc") else {}
    kind = sc[0]
    if kind == "help":
        return "📝 형식: /주식보유 종목이름(또는 코드) 평균가 [수량] [내 손절가]\n예) /주식보유 삼성전자 71000 10 65000 · /주식보유 AAPL 195.5 3 · /주식보유 BTC 92000"
    if kind == "list":
        if not stocks:
            return "📋 텔레그램으로 등록한 주식이 없습니다. (/주식보유 로 등록)"
        rows = [f"• {html.escape(h['name'])} ({h['symbol']}) 평균가 {h['avgPrice']:,g}" + (f" · {h['qty']:g}주" if h.get("qty") else "")
                + (f" · 내 손절 {h['customStop']:,g}" if h.get("customStop") else "") for h in stocks.values()]
        return "📋 <b>텔레그램으로 등록한 내 주식</b>\n" + "\n".join(rows) + "\n※ 아침·오후 리포트의 '내 보유종목'에서 매일 평가합니다."
    sym, cands = resolve_stock(sc[1])
    if not sym:
        return (f"❓ '{html.escape(sc[1])}'을(를) 찾지 못했어요." + (f" 혹시: {', '.join(cands)}" if cands else " 사이트 종목 목록에 있는 이름이나 코드로 보내 주세요."))
    name = ASSET_MAP[sym]["name"]
    if kind == "del":
        if stocks.pop(sym, None) is None:
            return f"ℹ️ {html.escape(name)}은(는) 텔레그램 등록 목록에 없어요."
        state["stocks_enc"] = encrypt(stocks, token)
        return f"🗑 {html.escape(name)} 보유 등록을 지웠습니다."
    _, _, price, qty, stop = sc
    stocks[sym] = dict(symbol=sym, name=name, avgPrice=price, qty=qty, customStop=stop, source="telegram",
                       since=datetime.now(KST).strftime("%Y-%m-%d"))
    state["stocks_enc"] = encrypt(stocks, token)
    return (f"📌 <b>{html.escape(name)}</b> ({sym}) 보유 등록 · 평균가 {price:,g}" + (f" · {qty:g}주" if qty else "")
            + (f" · 내 손절 {stop:,g}" if stop else " · 손절은 자동(전략 손절가 또는 평균가 -8%)")
            + "\n다음 아침·오후 리포트의 '내 보유종목'에서 손절선·매도 점검·익절 검토를 알려 드려요. 팔았으면: /주식정리 " + html.escape(name))


def night_status(state: dict, now: datetime) -> dict:
    n = state.get("night") or {"mode": "quiet"}
    if n.get("mode") == "tonight":
        until = datetime.fromisoformat(n["until"])
        if now >= until:
            n = {"mode": "quiet"}
            state["night"] = n
    quiet_hour = QUIET_START <= now.hour < QUIET_END
    allowed = (not quiet_hour) or n.get("mode") in ("always", "tonight")
    label = {"always": "해제됨 (밤에도 알림)", "tonight": f"오늘 밤만 해제 ({datetime.fromisoformat(n['until']):%m-%d %H:%M}까지)" if n.get("until") else "", "quiet": "켜짐 (00~07시 알림 없음)"}[n.get("mode", "quiet")]
    return {"mode": n.get("mode", "quiet"), "label": label, "quiet_hour": quiet_hour, "allowed": allowed}


def fmt_event(s: dict, e: dict, positions: dict | None = None, econ: list | None = None) -> str:
    txt = (f"{KIND_ICON.get(e['kind'], e['kind'])} · {s['icon']} <b>{html.escape(s['name'])}</b> ({s['code']}/{s['micro']})\n"
           f"   {html.escape(e['text'])}\n   신호 봉 {e['bar_kst']} · 기준가 {e['price']:,}")
    if e.get("pullback"):
        txt += f"\n   💡 눌림 매수 참고가 {e['pullback']:,} (기준가 − 0.25 ATR) · 2시간 안에 안 오면 시장가로 매수"
    if e["kind"].startswith("S_"):
        txt += "\n   🧪 시험용 숏 전략 (" + ("크루드 일봉 · 하락장 보험용, 1년 1~2번" if e.get("daily") else "금 1시간봉 · 최근 2년만 검증") + ") — 가상 매매로 지켜보는 중"
    if e["kind"].startswith("B_"):
        txt += "\n   📈 일봉 돌파 전략 (2계약: 절반은 50일선, 나머지는 180일 추세선에서 매도 · +1R이면 1계약 추가 · 25년 검증 · 1년 4~5번) — 가상 매매 기록 중"
    if e["kind"].startswith("V_"):
        txt += "\n   🔁 초기 반전 전략 (장기 하락 추세 끝자락에서 사서 180일 하방 추세선까지 보유 · +1R·+2R이면 1계약씩 추가, 첫 추가 뒤 본전 손절 · 25년 검증 · 1년 약 2번) — 가상 매매 기록 중"
    if e["kind"].startswith("P_"):
        txt += "\n   🎯 눌림 반등 전략 (나스닥 · 상승장 속 급한 눌림에서 사서 5일선 회복에 팖 · 25년 승률 71% · 추세 전략과 따로 움직여 서로 보완) — 가상 매매 기록 중"
    if e["kind"].startswith("C_"):
        txt += ("\n   🪙 코인 노란 선 전략 (체인링크 1시간봉 · 노란 선 3번+ 돌파 + 200선 위 + MACD 0선·시그널 위 · "
                "BTC 상승장이면 사다리로 끝까지, 하락장이면 +2 ATR에서 1/3 챙기고 본전 손절 · 2019~2022 +32% · 2023~2026 +41%)")
    if e["kind"] == "G_BUY" and e.get("star"):
        txt += "\n   ⭐ <b>60선 상승 전환</b> (4시간봉 60선이 막 오르기 시작) · 2018~ 시험: ⭐ 1회 +8.7% vs 나머지 +2.4% (BTC·XRP, 두 기간 모두)"
    if e["kind"].startswith("G_"):
        txt += ("\n   📊 코인 정배열 전략 (비트코인·리플 4시간봉 · 5>60>40 → 5>40>60 + 200선 위 + MACD 0선·시그널 위 · "
                "BTC 상승장이면 사다리로 끝까지, 하락장이면 +2 ATR에서 1/3 챙기고 본전 손절 · 안 본 2019~2022 검증: 비트코인 +814%·리플 +224%)")
    if e["kind"].startswith("K_"):
        txt += ("\n   📈📐 주식 노란 선 전략 (1시간봉 · 고점 3번+ 닿은 선 돌파 + 일봉 큰 흐름 상승 + 정배열 5>25>75 · 사다리 매도 · "
                "코스피 ⭐ 신호만 알림: 192번 승률 45% · 1회 +4.8% · 시장보다 +2.9%) — 참고 알림 · 운영 기록 중")
        if e.get("star2"):
            txt += ("\n   ⭐⭐ <b>강한 돌파 + 시장 좋음</b> (RSI 66↑ · 1년 고점 18% 안 · 60선보다 2.8 ATR 위 + 코스피 20일 +3% 또는 일봉 60선 상승 전환) · "
                    "코스피 그 당시 상위 150 시험: 1회 +5.8% (나머지 +0.3%)")
        elif e.get("star"):
            txt += ("\n   ⭐ <b>강한 돌파</b> (RSI 66↑ · 1년 고점 18% 안 · 60선보다 2.8 ATR 위 — 이미 힘이 붙은 종목) · "
                    "코스피 그 당시 상위 150 시험: 승률 45% · 1회 +4.5% (나머지 +0.3%)")
    if e["kind"].startswith("Q_"):
        txt += ("\n   🚀 코스닥 강한 돌파 (일봉 · 노란 선 2번+ 돌파 + 큰 흐름 상승 + 거래량 3배 · 사다리 매도 · "
                "2020~ 코스닥 80종목 1회 +11.8%, 승률 34% · 최근 1년은 약함) — 참고 알림 · 운영 기록 중")
    if e["kind"].startswith("H_"):
        txt += ("\n   🚀 안랩형 (코스닥 일봉 · 큰 흐름 상관없이 20일 최고가 + 이평선 모임 + 거래량 3배 + 고가 마감 + 1년 고점 30% 안 · "
                "2020~ 1년 약 40번 · 승률 34% · 1회 +15.6% · 크게 터질 때가 있지만 3번 중 2번은 손절) — 참고 · 소액")
    if e["kind"].startswith("Y_"):
        txt += "\n   📐 추세선 돌파 전략 (1시간봉 · 고점 3번+ 닿은 노란 선 + 일봉 큰 흐름 상승 · 2년 시험 1회 +1.24R, 승률 43% · 표본 70회) — 가상 매매 기록 중"
    if e["kind"].startswith("Z_"):
        txt += "\n   📐 일봉 추세선 돌파 (고점 2번+ 닿은 일봉 노란 선 + 큰 흐름 상승 · 25년 1회 +1.26R, 세 시대 모두 플러스) — 가상 매매 기록 중"
    if e["kind"].startswith("M_"):
        txt += "\n   📐 차트의 노란 선 · 참고 알림 (매매 기록 없음)" + (" — 고점 3번 이상 닿은 강한 선" if e.get("touches", 0) >= 3 else "")
    if e["kind"].startswith("T_"):
        txt += "\n   🌊 참고 알림 (매매 기록 없음) — 큰 추세가 오는 해에 크게 벌었던 신호 (예: 2024년 금), 다른 해는 본전 근처"
    rg = s.get("regime") or {}
    is_buyish = e["kind"].endswith(("BUY", "BUY_NEAR", "ADD")) or e["kind"] == "M_UP"
    if is_buyish and rg.get("up") is False:
        txt += (f"\n   ⚠️ <b>큰 흐름 하락</b> (일봉 50일선 &lt; 200일선, {rg.get('since')}부터) — 25년 시험: 하락 흐름에선 쉬는 편이 낙폭을 크게 줄임 → 신규 매수는 쉬거나 작게")
    elif is_buyish and rg.get("up"):
        txt += f"\n   📈 큰 흐름 상승 ✅ (일봉 50일선 > 200일선)"
    if e["kind"] in ("BUY", "BUY_NEAR"):
        txt += f"\n   손절 기준 1계약 위험: 마이크로 약 ${s['risk_micro']:,} · 표준 약 ${s['risk_std']:,}"
    if positions and s["code"] in positions:
        pos = positions[s["code"]]
        mine = pos.get("strategy") and strat_of_kind(e["kind"]) == pos["strategy"]
        is_exit = any(k in e["kind"] for k in ("SELL", "HALF", "STOP", "COVER", "REST"))
        if mine and is_exit:
            txt = "🚨 <b>내 포지션 매도 알림</b> (내가 산 전략)\n" + txt
        elif pos.get("strategy") and is_exit:
            txt += f"\n   ℹ️ 참고: 내 포지션은 {STRAT_INFO[pos['strategy']]['name']} 기준 — 이 신호는 다른 전략"
        txt += "\n   " + position_line(s, pos)
        an = position_analysis(s, pos)
        if an:
            txt += "\n   " + an
    econ = [x for x in (econ or []) if "Crude" not in x["title"] or s["code"] == "CL"]
    if econ:
        txt += "\n   ⚠️ 곧 발표: " + ", ".join(f"{x['ko']} {fmt_event_time(x['ts'])}" for x in econ[:3]) + " — 발표 전후 급변동 주의"
    return txt


def fmt_state(s: dict) -> str:
    st = s["state"]
    rg = s.get("regime") or {}
    flow = "" if rg.get("up") is None else (" · 큰 흐름 📈상승" if rg["up"] else " · 큰 흐름 ⏸하락(쉬기)")
    base = f"{s['icon']} <b>{html.escape(s['name'])}</b> {s['price']:,} ({s['day_chg_pct']:+.2f}%){flow} · "
    if st["status"] in ("없음",):
        cond = "200일선 위" if st.get("above200") else "200일선 아래"
        return base + f"관망 ({cond}, 20일선 기울기 {st.get('s20')})"
    if st["status"] == "매수 신호":
        return base + f"🟢 매수 신호 — 다음 봉 시가 매수 (손절 {st['stop']:,})"
    return base + f"💼 {st['status']} · 진입 {st['entry']:,} · 손절 {st['stop']:,} · 현재 {mark(st['r_now'], 2)} {st['r_now']:+.2f}R"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="futures_out/futures")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force-summary", action="store_true", help="현황 요약을 지금 보내기 (수동 실행 확인용)")
    args = ap.parse_args()
    out = Path(args.out)
    store = out / "store"
    out.mkdir(parents=True, exist_ok=True)
    state_path = out / "state.json"
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {}
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    chat = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    now = datetime.now(KST)

    replies = read_commands(token, chat, state, now)
    positions = decrypt(state["positions_enc"], token) if (state.get("positions_enc") and token) else {}
    live_since = int(state.setdefault("live_since", LIVE_SINCE_DEFAULT))
    cal = fetch_calendar(state.setdefault("calendar", {}))
    now_ts = int(now.timestamp())
    econ_soon = upcoming(cal, now_ts, 3)
    night = night_status(state, now)

    summaries, new_events, errors = [], [], []
    first_run = "last_event_ts" not in state
    last_ts = state.setdefault("last_event_ts", {})
    rolls_all = state.setdefault("rolls", {})
    for spec in FUTURES:
        try:
            summ, charts, rolls, events = analyze_symbol(spec, store, rolls_all.get(spec["symbol"], []))
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{spec['name']}: {exc}")
            continue
        rolls_all[spec["symbol"]] = [r for r in rolls if r.get("method") == "exact"]
        summaries.append(summ)
        for iv, x in charts.pop("long", {}).items():      # 긴 기간 차트는 파일을 따로 (화면에서 필요할 때만 받음)
            (out / f"long_{spec['code']}_{iv}.json").write_text(json.dumps(x, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        (out / f"chart_{spec['code']}.json").write_text(json.dumps(charts, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        # 전략별 중복 방지 기준점 (기울기 = 종목 기호, 사다리 = '종목|ladder')
        slope_evs = [e for e in events if not e.get("strategy")] if spec["symbol"] in SLOPE_ALERT_SYMBOLS else []
        groups = [(spec["symbol"], slope_evs)] + \
            [(spec["symbol"] + suf, [e for e in events if e.get("strategy") == nm]) for nm, suf in STRAT_SUFFIX.items()]
        for strat_key, evs in groups:
            if not evs and strat_key not in last_ts:
                continue
            if first_run or strat_key not in last_ts:
                # 처음 보는 전략이면 과거 신호는 보내지 않고 기준점만 잡음
                last_ts[strat_key] = max([e["ts"] for e in evs] + [0])
                continue
            prev = int(last_ts[strat_key])
            for e in evs:
                if e["ts"] > prev:
                    new_events.append((summ, e))

    # 🥇📐 금 1시간봉 노란선 돌파 (양방향 · 24시간 뒤 청산)
    gold_sum, gold_price = None, None
    for s in summaries:
        feed = s.pop("_gold_line", None)
        if not feed:
            continue
        gold_price = s["price"]
        try:
            from futures_engine import gold_line
            gold_line.update(state, feed, rest=(s.get("regime") or {}).get("up") is False)
            gold_sum = gold_line.summary(state, gold_price)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"금 노란선: {exc}")

    # 🪙 코인 노란 선 전략 (바이낸스 1시간봉)
    coins = []
    try:
        from futures_engine import coin_engine
        coin_since = int(state.setdefault("coin_since_v2", now_ts))     # 12-18 새 규칙(리플·체인링크)부터 다시 셈
        for cs in coin_engine.scan():
            evs, trs = cs.pop("_events", []), cs.pop("_trades", [])
            coins.append(cs)
            if cs.get("error"):
                errors.append(f"{cs['name']}: {cs['error']}")
                continue
            key = cs["symbol"] + "|coin"
            if first_run or key not in last_ts:
                last_ts[key] = max([e["ts"] for e in evs] + [0])
            else:
                new_events += [(cs, e) for e in evs if e["ts"] > int(last_ts[key]) and e["ts"] >= now_ts - RECENT_SEC]
            lt = [t for t in trs if t["entry_ts"] >= coin_since]
            cs["live"] = dict(since=datetime.fromtimestamp(coin_since, KST).strftime("%Y-%m-%d %H:%M"), n=len(lt),
                              win=sum(1 for t in lt if t["ret_pct"] > 0), ret_sum=round(sum(t["ret_pct"] for t in lt), 2),
                              trades=[dict(entry_kst=datetime.fromtimestamp(t["entry_ts"], KST).strftime("%m-%d %H:%M"),
                                           exit_kst=datetime.fromtimestamp(t["exit_ts"], KST).strftime("%m-%d %H:%M"), ret_pct=round(t["ret_pct"], 2)) for t in lt[-10:][::-1]])
    except Exception as exc:  # noqa: BLE001
        errors.append(f"코인: {exc}")

    # 📊 코인 정배열 전략 (바이낸스 4시간봉 · 비트코인 · 리플)
    coins_ma = []
    try:
        from futures_engine import coin_engine
        ma_since = int(state.setdefault("coinma_since", now_ts))
        for cs in coin_engine.scan_ma():
            evs, trs = cs.pop("_events", []), cs.pop("_trades", [])
            coins_ma.append(cs)
            if cs.get("error"):
                errors.append(f"{cs['name']}(정배열): {cs['error']}")
                continue
            key = cs["symbol"] + "|coinma"
            if first_run or key not in last_ts:
                last_ts[key] = max([e["ts"] for e in evs] + [0])
            else:
                new_events += [(cs, e) for e in evs if e["ts"] > int(last_ts[key]) and e["ts"] >= now_ts - RECENT_SEC]
            lt = [t for t in trs if t["entry_ts"] >= ma_since]
            cs["live"] = dict(since=datetime.fromtimestamp(ma_since, KST).strftime("%Y-%m-%d %H:%M"), n=len(lt),
                              win=sum(1 for t in lt if t["ret_pct"] > 0), ret_sum=round(sum(t["ret_pct"] for t in lt), 2),
                              trades=[dict(entry_kst=datetime.fromtimestamp(t["entry_ts"], KST).strftime("%m-%d %H:%M"),
                                           exit_kst=datetime.fromtimestamp(t["exit_ts"], KST).strftime("%m-%d %H:%M"), ret_pct=round(t["ret_pct"], 2)) for t in lt[-10:][::-1]])
    except Exception as exc:  # noqa: BLE001
        errors.append(f"코인 정배열: {exc}")

    # 🧭 금 + 코인 4시간봉 양방향 — 모의 기록만 (알림 없음)
    trend4h_sum = None
    try:
        from futures_engine import trend4h
        errors += trend4h.update(state)
        trend4h_sum = trend4h.summary(state)
    except Exception as exc:  # noqa: BLE001
        errors.append(f"4시간봉 양방향: {exc}")

    # 📐 금 + 코인 상위 12개 추세선 3개 다수결 — 모의 기록만 (알림 없음)
    line3_sum = None
    try:
        from futures_engine import line3
        errors += line3.update(state)
        line3_sum = line3.summary(state)
    except Exception as exc:  # noqa: BLE001
        errors.append(f"추세선 3개: {exc}")

    # 🛢 원유 일봉 매수(정식) · 매도(참고) — 원유 ETF 일봉
    oil_sum = None
    try:
        from futures_engine import oil_daily
        errors += oil_daily.update(state)
        oil_sum = oil_daily.summary(state)
    except Exception as exc:  # noqa: BLE001
        errors.append(f"원유 일봉: {exc}")

    # 📈📐 주식 노란 선 전략 (미국 29 · 코스피 29, 야후 1시간봉) — 실패해도 선물·코인 알림은 그대로
    stocks = []
    try:
        from futures_engine import stock_tl_engine
        stock_since = int(state.setdefault("stock_since", now_ts))
        for ss in stock_tl_engine.scan():
            evs, trs = ss.pop("_events", []), ss.pop("_trades", [])
            stocks.append(ss)
            if ss.get("error"):
                continue
            key = ss["symbol"] + "|stocktl"
            if first_run or key not in last_ts:
                last_ts[key] = max([e["ts"] for e in evs] + [0])
            else:
                new_events += [(ss, e) for e in evs if e["ts"] > int(last_ts[key]) and e["ts"] >= now_ts - RECENT_SEC]
            lt = [t for t in trs if t["entry_ts"] >= stock_since]
            ls_ = [t for t in lt if t.get("star")]
            ls2 = [t for t in lt if t.get("star2")]
            ss["live"] = dict(n=len(lt), win=sum(1 for t in lt if t["ret_pct"] > 0), ret_sum=round(sum(t["ret_pct"] for t in lt), 2),
                              star_n=len(ls_), star_win=sum(1 for t in ls_ if t["ret_pct"] > 0), star_ret_sum=round(sum(t["ret_pct"] for t in ls_), 2),
                              star2_n=len(ls2), star2_win=sum(1 for t in ls2 if t["ret_pct"] > 0), star2_ret_sum=round(sum(t["ret_pct"] for t in ls2), 2),
                              trades=[dict(entry_kst=datetime.fromtimestamp(t["entry_ts"], KST).strftime("%m-%d %H:%M"),
                                           exit_kst=datetime.fromtimestamp(t["exit_ts"], KST).strftime("%m-%d %H:%M"), ret_pct=round(t["ret_pct"], 2)) for t in lt[-5:][::-1]])
        bad = [x["name"] for x in stocks if x.get("error")]
        if len(bad) > 10:
            errors.append(f"주식 노란 선: {len(bad)}종목 시세 실패")
    except Exception as exc:  # noqa: BLE001
        errors.append(f"주식 노란 선: {exc}")
    # 🚀 코스닥 강한 돌파 (일봉 · 사이트 코스닥 + 안랩) — 장 마감 뒤 완성된 일봉만, 실패해도 다른 알림은 그대로
    kosdaq, kosdaq_summary = [], None
    try:
        if not KOSDAQ_ALERTS:
            raise StopIteration
        from futures_engine import kosdaq_engine
        kq_since = int(state.setdefault("kosdaq_since", now_ts))
        for ks in kosdaq_engine.scan():
            evs, trs = ks.pop("_events", []), ks.pop("_trades", [])
            kosdaq.append(ks)
            if ks.get("error"):
                continue
            key = ks["symbol"] + "|kosdaq"
            if first_run or key not in last_ts:
                last_ts[key] = max([e["ts"] for e in evs] + [0])
            else:
                new_events += [(ks, e) for e in evs if e["ts"] > int(last_ts[key]) and e["ts"] >= now_ts - RECENT_SEC]
            lt = [t for t in trs if t["entry_ts"] >= kq_since]
            la = [t for t in ks.pop("_ahn_trades", []) if t["entry_ts"] >= kq_since]
            ks["live"] = dict(n=len(lt), win=sum(1 for t in lt if t["ret_pct"] > 0), ret_sum=round(sum(t["ret_pct"] for t in lt), 2),
                              ahn_n=len(la), ahn_win=sum(1 for t in la if t["ret_pct"] > 0), ahn_ret_sum=round(sum(t["ret_pct"] for t in la), 2))
        bad = [x["name"] for x in kosdaq if x.get("error")]
        if len(bad) > 15:
            errors.append(f"코스닥 강한 돌파: {len(bad)}종목 시세 실패")
        lv = [x["live"] for x in kosdaq if x.get("live")]
        kosdaq_summary = dict(since=datetime.fromtimestamp(kq_since, KST).strftime("%Y-%m-%d %H:%M"), n=sum(x["n"] for x in lv),
                              win=sum(x["win"] for x in lv), ret_sum=round(sum(x["ret_sum"] for x in lv), 2),
                              ahn_n=sum(x["ahn_n"] for x in lv), ahn_win=sum(x["ahn_win"] for x in lv), ahn_ret_sum=round(sum(x["ahn_ret_sum"] for x in lv), 2),
                              bt_ahn=dict(n=sum((x.get("backtest") or {}).get("ahn_n", 0) for x in kosdaq), win=sum((x.get("backtest") or {}).get("ahn_win", 0) for x in kosdaq),
                                          ret_sum=round(sum((x.get("backtest") or {}).get("ahn_ret_sum", 0) for x in kosdaq), 1)),
                              bt=dict(n=sum((x.get("backtest") or {}).get("n", 0) for x in kosdaq), win=sum((x.get("backtest") or {}).get("win", 0) for x in kosdaq),
                                      ret_sum=round(sum((x.get("backtest") or {}).get("ret_sum", 0) for x in kosdaq), 1)))
    except StopIteration:
        pass
    except Exception as exc:  # noqa: BLE001
        errors.append(f"코스닥 강한 돌파: {exc}")
    stock_summary = None
    if stocks:
        lv = [x["live"] for x in stocks if x.get("live")]
        stock_summary = dict(since=datetime.fromtimestamp(int(state.get("stock_since", now_ts)), KST).strftime("%Y-%m-%d %H:%M"),
                             n=sum(x["n"] for x in lv), win=sum(x["win"] for x in lv), ret_sum=round(sum(x["ret_sum"] for x in lv), 2),
                             star_n=sum(x.get("star_n", 0) for x in lv), star_win=sum(x.get("star_win", 0) for x in lv),
                             star_ret_sum=round(sum(x.get("star_ret_sum", 0) for x in lv), 2),
                             star2_n=sum(x.get("star2_n", 0) for x in lv), star2_ret_sum=round(sum(x.get("star2_ret_sum", 0) for x in lv), 2),
                             bt_star2=dict(n=sum((x.get("backtest") or {}).get("star2_n", 0) for x in stocks), win=sum((x.get("backtest") or {}).get("star2_win", 0) for x in stocks),
                                           ret_sum=round(sum((x.get("backtest") or {}).get("star2_ret_sum", 0) for x in stocks), 1)),
                             bt_star=dict(n=sum((x.get("backtest") or {}).get("star_n", 0) for x in stocks), win=sum((x.get("backtest") or {}).get("star_win", 0) for x in stocks),
                                          ret_sum=round(sum((x.get("backtest") or {}).get("star_ret_sum", 0) for x in stocks), 1)),
                             bt={m: dict(n=sum(x["backtest"]["n"] for x in stocks if x.get("market") == m and x.get("backtest")),
                                         win=sum(x["backtest"]["win"] for x in stocks if x.get("market") == m and x.get("backtest")),
                                         ret_sum=round(sum(x["backtest"]["ret_sum"] for x in stocks if x.get("market") == m and x.get("backtest")), 1))
                                 for m in ("US", "KR")})

    # 가상 매매: 체결 시각(알림 + 10분)이 지난 건을 1분봉으로 확정
    spec_by_code = {f["code"]: f for f in FUTURES}
    paper_msgs = [m for key in paper.BOOKS for m in paper.resolve(state, store, spec_by_code, now_ts, key)]

    # 보낼지 결정
    pending = state.setdefault("pending", [])
    msgs = []
    for r in replies:
        msgs.append(r)
    # 금 노란선: 밤에는 outbox에 두었다가 07시 뒤 보냄. ⭐ 상급 돌파와 같은 봉이면 그 알림 아래에 묶음
    gold_out = list((state.get("paper_gold_line") or {}).get("outbox") or []) if (night["allowed"] and gold_price) else []
    gold_same = {x["id"]: x for x in gold_out if x["kind"] == "in"}
    gold_joined = set()
    alert_events = [(s, e) for s, e in new_events if not is_muted(e, s, positions)]
    quiet_buys = [(s, e) for s, e in alert_events if is_quiet_buy(e, s)]
    alert_events = [(s, e) for s, e in alert_events if not is_quiet_buy(e, s)]
    if alert_events or quiet_buys:
        lines = []
        buttons = []
        for s, e in alert_events:
            if e["kind"] in paper.BUY_KINDS:
                sid = strat_of_kind(e["kind"])
                label = f"✅ 샀어요 · {s['icon']}{s['name']} {STRAT_INFO[sid]['name']} @{e['price']:,}"
                if sid == "S":
                    label = label.replace("샀어요", "숏 들어갔어요")
                buttons.append([{"text": label[:64], "callback_data": f"buy|{s['code']}|{sid}|{e['price']}"[:64]}])
            if e["kind"] in paper.ADD_KINDS:
                sid = strat_of_kind(e["kind"])
                label = f"➕ 추가했어요 · {s['icon']}{s['name']} {STRAT_INFO[sid]['name']} @{e['price']:,}"
                buttons.append([{"text": label[:64], "callback_data": f"add|{s['code']}|{sid}|{e['price']}"[:64]}])
            ln = fmt_event(s, e, positions, econ_soon)
            if e["kind"] in paper.SELL_KINDS:
                pl = paper.open_line(state, s, paper.book_of(e["kind"]))
                if pl:
                    ln += "\n   " + pl
            if e["kind"] == "Y_BUY" and s["code"] == "GC" and e["ts"] in gold_same:
                ln += "\n" + gold_line.text(dict(gold_same[e["ts"]], same=False), gold_price)
                gold_joined.add(e["ts"])
            lines.append(ln)
        if quiet_buys:
            lines.append("ℹ️ <i>큰 흐름 하락이라 쉬는 매수 신호 (참고 · 가상 매매엔 기록)</i>: " +
                         " · ".join(f"{s['icon']}{html.escape(s['name'])} {html.escape(STRAT_INFO[strat_of_kind(e['kind'])]['name'])} @{e['price']:,}"
                                    for s, e in quiet_buys))
        if night["allowed"]:
            body = "⚡ <b>선물 알림</b>\n\n" + "\n\n".join(lines)
            msgs.append((body, buttons) if buttons else body)
        else:
            pending.extend(lines)
            state.setdefault("pending_buttons", []).extend(buttons)
    gold_txt = [gold_line.text(x, gold_price) for x in gold_out if not (x["kind"] == "in" and x["id"] in gold_joined)]
    if gold_txt:
        msgs.append("\n\n".join(gold_txt))
    # 원유 일봉: 밤에는 outbox에 두었다가 07시 뒤 보냄
    oil_out = list((state.get("paper_oil_daily") or {}).get("outbox") or []) if (night["allowed"] and oil_sum) else []
    if oil_out:
        oil_px = next((s["price"] for s in summaries if s["code"] == "CL"), None)
        msgs.append("\n\n".join(oil_daily.text(x, oil_px) for x in oil_out))
    key_msg = key_notice.notice(state, now.date()) if night["allowed"] else None
    if key_msg:
        msgs.append(key_msg[1])
    # 내 포지션 손절선 도달 (한 번만)
    pos_changed = False
    for s in summaries:
        p_ = positions.get(s["code"])
        if p_ and p_.get("strategy") and not p_.get("exit_alerted"):
            an = position_analysis(s, p_)
            if an and "보유 상태가 아님" in an:
                (msgs if night["allowed"] else pending).append(f"🚨 <b>내 포지션 점검</b> · {s['icon']} {html.escape(s['name'])}\n   " + position_line(s, p_) + "\n   " + an)
                p_["exit_alerted"] = True
                pos_changed = True
        short_ = bool(p_) and p_.get("side") == "short"
        if p_ and p_.get("stop") and not p_.get("stop_alerted") and ((s["price"] >= p_["stop"]) if short_ else (s["price"] <= p_["stop"])):
            line = f"⛔ <b>내 손절선 도달</b> · {s['icon']} {html.escape(s['name'])} 현재 {s['price']:,} {'≥' if short_ else '≤'} 내 손절 {p_['stop']:,}\n   " + position_line(s, p_)
            (msgs if night["allowed"] else pending).append(line)
            p_["stop_alerted"] = True
            pos_changed = True
    if pos_changed:
        state["positions_enc"] = encrypt(positions, token)
    if state.pop("_want_status", False):
        args.force_summary = True
    # 매일 현황 요약은 보내지 않음 (신호·임박 때만 알림). 수동 실행에서 요청할 때만 보냄
    morning_due = False
    if paper_msgs:
        (msgs if night["allowed"] else pending).extend(paper_msgs)
    flushed = False
    if pending and night["allowed"]:
        pb = state.pop("pending_buttons", [])
        body = "🌙 <b>밤사이 선물 신호</b> (00~07시)\n\n" + "\n\n".join(pending)
        msgs.append((body, pb) if pb else body)
        state["pending"] = []
        flushed = True
    if (morning_due or args.force_summary) and summaries:
        body = "\n".join(fmt_state(s) + (("\n   " + position_line(s, positions[s["code"]])
                                            + (("\n   " + position_analysis(s, positions[s["code"]])) if position_analysis(s, positions[s["code"]]) else ""))
                                           if s["code"] in positions else "") for s in summaries)
        nxt = upcoming(cal, now_ts, 72)
        cal_txt = ("\n\n📅 3일 안 주요 지표: " + ", ".join(f"{x['ko']} {fmt_event_time(x['ts'])}" for x in nxt[:5])) if nxt else ""
        msgs.append(f"☀️ <b>선물 현황</b> {now:%m-%d %H:%M}\n{body}{cal_txt}\n\n야간 알림 제한: {night['label']}\n🔗 {SITE_URL}")
        state["last_morning"] = now.strftime("%Y-%m-%d")

    sent_ok = all(send(token, chat, m, args.dry_run) for m in msgs) if msgs else True
    if sent_ok:
        if key_msg:
            state["key_notice"] = key_msg[0]
        if gold_out:
            state["paper_gold_line"]["outbox"] = []
        if oil_out:
            state["paper_oil_daily"]["outbox"] = []
        for s, e in new_events:
            k_ = s["symbol"] + STRAT_SUFFIX.get(e.get("strategy") or "", "")
            last_ts[k_] = max(int(last_ts.get(k_, 0)), e["ts"])
        if flushed:
            paper.mark_sent(state, now_ts)   # 밤사이 보류했다가 지금 보낸 신호 → 지금 기준 10분 뒤 체결
        if new_events:
            paper.queue_actions(state, new_events, now_ts if night["allowed"] else None)

    bot_user = ""
    if token:
        me = tg("getMe", token)
        bot_user = (me.get("result") or {}).get("username", "") if me.get("ok") else ""
    for nm, tk in (("ladder", "_ladder_trades"), ("reclaim", "_reclaim_trades"), ("short", "_short_trades"), ("breakout", "_breakout_trades"), ("reversal", "_reversal_trades"), ("dip", "_dip_trades"), ("tl_hour", "_tl_hour_trades"), ("tl_day", "_tl_day_trades")):
        since = int(state.setdefault(f"{nm}_since", now_ts))
        for s in summaries:
            lt = [t for t in s.pop(tk, []) if t["entry_ts"] >= since]
            if nm in s:
                u = [t["micro"] for t in lt]
                s[nm]["live"] = dict(since=datetime.fromtimestamp(since, KST).strftime("%Y-%m-%d %H:%M"), n=len(lt),
                                     win=round(sum(x > 0 for x in u) / len(u) * 100) if u else None, micro_total=round(sum(u), 1))
    live_all = []
    for s in summaries:
        trades = [t for t in s.pop("_trades_all", []) if t["entry_ts"] >= live_since]
        live_all += trades
        u = [t["micro"] for t in trades]
        s["live"] = dict(n=len(trades), win=round(sum(x > 0 for x in u) / len(u) * 100) if u else None,
                         avg_r=round(sum(t["r"] for t in trades) / len(trades), 2) if trades else None,
                         micro_total=round(sum(u), 1),
                         trades=[dict(entry_kst=datetime.fromtimestamp(t["entry_ts"], KST).strftime("%m-%d %H:%M"),
                                      exit_kst=datetime.fromtimestamp(t["exit_ts"], KST).strftime("%m-%d %H:%M"),
                                      r=round(t["r"], 2), micro=round(t["micro"], 1)) for t in trades[-20:][::-1]],
                         events=[e for e in s["recent_events"] if e["ts"] >= live_since])
    u_all = [t["micro"] for t in live_all]
    live_total = dict(since=datetime.fromtimestamp(live_since, KST).strftime("%Y-%m-%d %H:%M"), n=len(live_all),
                      micro_total=round(sum(u_all), 1), win=round(sum(x > 0 for x in u_all) / len(u_all) * 100) if u_all else None)
    calendar_week = [dict(time_kst=fmt_event_time(x["ts"]), ts=x["ts"], ko=x["ko"], title=x["title"], impact=x["impact"])
                     for x in cal if now_ts - 6 * 3600 <= x["ts"] <= now_ts + 8 * 86400]
    latest = dict(updated_kst=now.strftime("%Y-%m-%d %H:%M"), items=summaries, errors=errors, live=live_total, calendar=calendar_week,
                  paper=paper.summary(state, paper.BOOK_SLOPE), paper_ladder=paper.summary(state, paper.BOOK_LADDER),
                  paper_reclaim=paper.summary(state, paper.BOOK_RECLAIM), paper_short=paper.summary(state, paper.BOOK_SHORT),
                  paper_breakout=paper.summary(state, paper.BOOK_BREAKOUT), paper_reversal=paper.summary(state, paper.BOOK_REVERSAL), paper_dip=paper.summary(state, paper.BOOK_DIP),
                  paper_tl_hour=paper.summary(state, paper.BOOK_TLH), paper_tl_day=paper.summary(state, paper.BOOK_TLD), coins=coins, coins_ma=coins_ma, trend4h=trend4h_sum, line3=line3_sum, gold_line=gold_sum, oil_daily=oil_sum,
                  stocks=stocks, stock_summary=stock_summary, kosdaq=kosdaq, kosdaq_summary=kosdaq_summary,
                  night=night, bot_username=bot_user, quiet_hours=f"{QUIET_START:02d}:00~{QUIET_END:02d}:00",
                  rule=dict(buy="20일선 기울기 상승 전환 + 200일선 위·상승 + RSI ≥ 50 (1시간봉 완성 봉 기준, 다음 봉 시가)",
                            stop="처음 손절 1.5 × ATR",
                            sell_half="금·나스닥: 기울기 꺾이면 절반, 종가 200일선 아래면 나머지",
                            sell_all="크루드 오일: 기울기 꺾이면 전부"))
    if token and chat:
        state["chat_enc"] = encrypt({"chat": chat}, token)     # 맥 1분 감시기가 토큰만으로 채팅 ID를 찾을 수 있게 (봇 토큰으로 암호화)
    (out / "latest.json").write_text(json.dumps(latest, ensure_ascii=False, indent=1), encoding="utf-8")
    state_path.write_text(json.dumps(state, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[선물] {now:%m-%d %H:%M} 종목 {len(summaries)}개 · 새 신호 {len(new_events)}건 · 보낸 메시지 {len(msgs)}개 · 야간 {night['label']} · 오류 {errors}")
    return 0 if summaries else 1


if __name__ == "__main__":
    sys.exit(main())
