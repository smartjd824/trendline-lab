"""선물 알림 부가 기능: 경제지표 일정 · 내 포지션(암호화 보관) · 실전 기록."""

from __future__ import annotations

from signfmt import pl_usd
import base64
import hashlib
import json
import time
from datetime import datetime, timedelta, timezone
from typing import Any

import httpx

KST = timezone(timedelta(hours=9))
CAL_URLS = ["https://nfs.faireconomy.media/ff_calendar_thisweek.json",
            "https://nfs.faireconomy.media/ff_calendar_nextweek.json"]
# 선물에 큰 영향을 주는 미국 지표 (중요도 '높음' 전부 + 원유 재고)
EXTRA_TITLES = ("Crude Oil Inventories",)
KO_TITLES = {
    "CPI": "소비자물가(CPI)", "Core CPI": "근원 소비자물가", "PPI": "생산자물가(PPI)", "Core PPI": "근원 생산자물가",
    "Non-Farm Employment Change": "비농업 고용", "Unemployment Rate": "실업률", "FOMC": "FOMC(금리)",
    "Federal Funds Rate": "기준금리 결정", "FOMC Statement": "FOMC 성명", "FOMC Press Conference": "FOMC 기자회견",
    "FOMC Meeting Minutes": "FOMC 의사록", "Core PCE Price Index": "근원 PCE 물가", "GDP": "GDP 성장률",
    "Retail Sales": "소매판매", "Core Retail Sales": "근원 소매판매", "ISM Manufacturing PMI": "ISM 제조업",
    "ISM Services PMI": "ISM 서비스업", "Crude Oil Inventories": "원유 재고(EIA)", "JOLTS Job Openings": "구인 건수(JOLTS)",
    "Unemployment Claims": "신규 실업수당 청구", "ADP Non-Farm Employment Change": "ADP 고용", "Fed Chair": "연준 의장 발언",
}


def ko_title(t: str) -> str:
    for k in sorted(KO_TITLES, key=len, reverse=True):
        if k in t:
            rest = t.replace(k, "").strip()
            return KO_TITLES[k] + (f" {rest}" if rest else "")
    return t


def fetch_calendar(cache: dict) -> list[dict[str, Any]]:
    """6시간에 한 번만 받아 cache(state)에 보관."""
    if cache.get("events") is not None and time.time() - float(cache.get("fetched", 0)) < 6 * 3600:
        return cache["events"]
    out = []
    for url in CAL_URLS:
        try:
            r = httpx.get(url, timeout=15, headers={"User-Agent": "Mozilla/5.0"})
            if r.status_code != 200:
                continue
            for e in r.json():
                if e.get("country") != "USD":
                    continue
                title = e.get("title", "")
                if e.get("impact") != "High" and not any(x in title for x in EXTRA_TITLES):
                    continue
                try:
                    ts = int(datetime.fromisoformat(e["date"]).timestamp())
                except Exception:
                    continue
                out.append(dict(ts=ts, title=title, ko=ko_title(title), impact=e.get("impact", "")))
        except Exception:
            continue
    if out:
        out = sorted({(x["ts"], x["title"]): x for x in out}.values(), key=lambda x: x["ts"])
        cache.update(events=out, fetched=time.time())
    return cache.get("events") or []


def upcoming(events: list[dict], now_ts: int, hours: float) -> list[dict]:
    return [e for e in events if now_ts - 3600 <= e["ts"] <= now_ts + hours * 3600]


def fmt_event_time(ts: int) -> str:
    return datetime.fromtimestamp(ts, KST).strftime("%m-%d(%a) %H:%M").replace("Mon", "월").replace("Tue", "화") \
        .replace("Wed", "수").replace("Thu", "목").replace("Fri", "금").replace("Sat", "토").replace("Sun", "일")


# ---------------------------------------------------------------- 내 포지션 (공개 브랜치에 저장되므로 암호화)
def _key(secret: str) -> bytes:
    return hashlib.sha256(("futures-positions:" + secret).encode()).digest()


def _stream(key: bytes, n: int, nonce: bytes) -> bytes:
    out = b""
    i = 0
    while len(out) < n:
        out += hashlib.sha256(key + nonce + i.to_bytes(8, "big")).digest()
        i += 1
    return out[:n]


def encrypt(obj: Any, secret: str) -> str:
    raw = json.dumps(obj, ensure_ascii=False).encode()
    nonce = hashlib.sha256(str(time.time_ns()).encode()).digest()[:12]
    ks = _stream(_key(secret), len(raw), nonce)
    mac = hashlib.sha256(_key(secret) + nonce + raw).digest()[:8]
    return base64.b64encode(nonce + mac + bytes(a ^ b for a, b in zip(raw, ks))).decode()


def decrypt(blob: str, secret: str) -> Any:
    try:
        b = base64.b64decode(blob)
        nonce, mac, ct = b[:12], b[12:20], b[20:]
        raw = bytes(a ^ c for a, c in zip(ct, _stream(_key(secret), len(ct), nonce)))
        if hashlib.sha256(_key(secret) + nonce + raw).digest()[:8] != mac:
            return {}
        return json.loads(raw)
    except Exception:
        return {}


# 내가 산 전략 (알림 종류 앞글자 → 전략) — '샀어요' 버튼·/보유 명령의 전략 이름
STRAT_INFO = {
    "X": dict(name="기울기 전략", key=None, words=("기울기",), qty=1),
    "L": dict(name="🪜 사다리 전략", key="ladder", words=("사다리",), qty=1),
    "R": dict(name="🔄 120선 회복 전략", key="reclaim", words=("회복", "120"), qty=1),
    "S": dict(name="🔻 숏 전략", key="short", words=("숏",), qty=1),
    "B": dict(name="📈 일봉 돌파 전략", key="breakout", words=("돌파",), qty=2),
    "V": dict(name="🔁 초기 반전 전략", key="reversal", words=("반전",), qty=1),
    "P": dict(name="🎯 눌림 반등 전략", key="dip", words=("반등", "눌림"), qty=1),
    "Y": dict(name="📐 추세선 돌파 (1시간봉)", key="tl_hour", words=("추세선",), qty=1),
    "Z": dict(name="📐 일봉 추세선 돌파", key="tl_day", words=("일봉추세선",), qty=1),
}


def strat_of_kind(kind: str) -> str:
    return kind[0] if len(kind) > 1 and kind[1] == "_" and kind[0] in STRAT_INFO else "X"


def position_analysis(s: dict, pos: dict) -> str | None:
    """내가 산 전략 기준 분석 한 줄: 그 전략의 매도선까지 거리 · 손절 · 전략 상태."""
    sid = pos.get("strategy")
    if not sid or sid not in STRAT_INFO:
        return None
    info = STRAT_INFO[sid]
    st = (s.get(info["key"]) or {}).get("state") if info["key"] else s.get("state")
    if not st:
        return f"🧭 내 기준({info['name']}): 이 종목은 이 전략 대상이 아님"
    price = s["price"]
    short = pos.get("side") == "short"
    status = st.get("status") or ""
    if status in ("매수 신호", "숏 신호"):
        return f"🧭 내 기준({info['name']}): 전략도 다음 봉 시가에 {'숏' if short else '매수'} 예정 — 같은 흐름"
    if "보유" in status and st.get("take_profit"):
        line = st.get("line")
        parts = [f"이익 실현 기준: 종가 > 5일선 {line:,} ({(line - price) / price * 100:+.1f}% 남음)" if line is not None else "이익 실현 기준: 5일선 회복",
                 f"남은 기간 {st.get('days_left')}일", f"전략 손절 {st['stop']:,}"]
        if st.get("pending"):
            parts.append("⚠️ 다음 봉 매도 예정")
        return f"🧭 내 기준({info['name']}): " + " · ".join(parts)
    if "보유" in status:
        parts = []
        line = st.get("line")
        if line is not None:
            gap = (price - line) / price * 100 * (-1 if short else 1)
            parts.append(f"매도 기준 {st.get('stage') or st.get('line_name') or '기준선'} {line:,} ({gap:.1f}% 여유)")
        elif sid == "X":
            parts.append(f"매도 기준: 20일선 기울기 꺾임 (지금 기울기 {s['state'].get('s20')})")
        if st.get("stop") is not None:
            parts.append(f"전략 손절 {st['stop']:,}")
        if st.get("pending"):
            parts.append("⚠️ 다음 봉 매도 예정")
        return f"🧭 내 기준({info['name']}): " + " · ".join(parts)
    return f"🧭 내 기준({info['name']}): ⚠️ 이 전략은 지금 보유 상태가 아님 (매도 신호·손절이 이미 났음) → 매도 검토"


def parse_position_cmd(cmd: str) -> tuple[str, dict | None] | None:
    """텔레그램 명령 해석.
    pos_NQ_26800p25_2_MNQ[_26500]  → NQ 26800.25에 마이크로 2계약 (손절 26500 선택)
    pos_NQ_close / 정리 NQ          → 등록 해제
    '보유 NQ 26800.25 2 마이크로 26500' 처럼 띄어쓰기 형식도 허용
    """
    c = cmd.strip()
    if c.startswith("pos_"):
        parts = c[4:].split("_")
    elif c.startswith(("보유", "정리")):
        parts = c.split()
        if parts[0] == "정리":
            return (parts[1].upper(), None) if len(parts) > 1 else None
        parts = parts[1:]
    else:
        return None
    if not parts:
        return None
    strategy = None
    for sid, info in STRAT_INFO.items():   # '반전'·'돌파' 같은 전략 이름이 들어 있으면 그 전략 기준으로
        for w in info["words"]:
            if w in parts[1:]:
                strategy = sid
                parts = [x for x in parts if x != w]
    code = parts[0].upper()
    if len(parts) >= 2 and parts[1].lower() in ("close", "정리"):
        return code, None
    try:
        price = float(parts[1].replace("p", "."))
        qty = int(parts[2]) if len(parts) > 2 else 1
        size = (parts[3] if len(parts) > 3 else "micro").lower()
        size = "std" if size in ("std", "표준", "nq", "gc", "cl") else "micro"
        stop = float(parts[4].replace("p", ".")) if len(parts) > 4 else None
    except Exception:
        return None
    return code, dict(entry=price, qty=max(1, qty), size=size, stop=stop, since=datetime.now(KST).strftime("%m-%d %H:%M"),
                      strategy=strategy, side="short" if strategy == "S" else "long")


def position_line(s: dict, pos: dict) -> str:
    """내 포지션 손익 한 줄."""
    tv = s["micro_tick_value"] if pos["size"] == "micro" else s["tick_value"]
    sg = -1 if pos.get("side") == "short" else 1
    pnl = sg * (s["price"] - pos["entry"]) / s["tick"] * tv * pos["qty"]
    name = s["micro"] if pos["size"] == "micro" else s["code"]
    stop_txt = f" · 내 손절 {pos['stop']:,}" if pos.get("stop") else ""
    strat = f" [{STRAT_INFO[pos['strategy']]['name']}]" if pos.get("strategy") in STRAT_INFO else ""
    return f"💼 내 {'숏 ' if sg < 0 else ''}포지션{strat}: {name} {pos['qty']}계약 @ {pos['entry']:,} → 현재 {s['price']:,} ({pl_usd(pnl)}){stop_txt}"


# ------------------------------------------------------------------ 주식·코인 보유 등록 (텔레그램 → 아침·오후 주식 리포트에서 평가)
def resolve_stock(q: str) -> tuple[str | None, list[str]]:
    """이름·종목코드로 사이트 종목 찾기. (찾은 기호 또는 None, 후보 이름들)"""
    from config import ASSET_MAP
    q = q.strip()
    if not q:
        return None, []
    qu = q.upper()
    if qu in ASSET_MAP:
        return qu, []
    for suf in (".KS", ".KQ", "-USD"):
        if qu + suf in ASSET_MAP:
            return qu + suf, []
    exact = [k for k, a in ASSET_MAP.items() if a["name"].replace(" ", "").lower() == q.replace(" ", "").lower()]
    if len(exact) == 1:
        return exact[0], []
    part = [k for k, a in ASSET_MAP.items() if q.replace(" ", "").lower() in a["name"].replace(" ", "").lower()]
    if len(part) == 1:
        return part[0], []
    return None, [ASSET_MAP[k]["name"] for k in (exact or part)][:8]


def parse_stock_cmd(cmd: str) -> tuple | None:
    """'주식보유 삼성전자 71000 10 [손절가]' · '주식정리 삼성전자' · '주식목록'"""
    c = cmd.strip()
    if c in ("주식목록", "주식"):
        return ("list",)
    if c.startswith("주식정리"):
        q = c[len("주식정리"):].strip()
        return ("del", q) if q else None
    if not c.startswith("주식보유"):
        return None
    parts = c[len("주식보유"):].split()
    if len(parts) < 2:
        return ("help",)
    # 이름에 띄어쓰기가 있을 수 있음 → 뒤에서부터 숫자만 떼어냄
    nums = []
    while len(parts) > 1 and parts[-1].replace(",", "").replace(".", "", 1).isdigit() and len(nums) < 3:   # 맨 앞(종목)은 남김 — 코드가 숫자여도
        nums.insert(0, float(parts.pop().replace(",", "")))
    if not parts or not nums:
        return ("help",)
    price = nums[0]
    qty = nums[1] if len(nums) > 1 else None
    stop = nums[2] if len(nums) > 2 else None
    return ("add", " ".join(parts), price, qty, stop)
