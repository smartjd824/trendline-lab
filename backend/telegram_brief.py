"""
읽기 쉬운 텔레그램 요약 메시지 — '다 보여주되 한 줄씩 쉽게'.

구성 (보기 쉽게 — 2026-12 정리):
  1. 💼 내 보유종목 (등록한 종목이 있을 때만)  ← MY_HOLDINGS_JSON · 텔레그램 /주식보유
  2. 🌍 지수 흐름 (시장별 날씨 + 주요 지수·매크로)
  3. 🎯 전략 맞춤 순위 (시장별 상위 5 · backend.strategy_fit 점수: 큰 흐름 · 노란 선 · 5>20>40 · 60선 전환 · 과열)
  4. 🔥 강세 테마 상위 3
  5. 🔗 자세히 보기
  (모의 포트폴리오 주문 · 규칙 비교 · 상승확률 · 돌파 임박 · 추세 이탈 목록은 텔레그램에서 뺌 — 웹 대시보드에 그대로 있음)
Telegram parse_mode=HTML 용 — 동적 텍스트는 모두 이스케이프.
"""

from __future__ import annotations

from signfmt import pct, pl_pct
import html
import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

KST = timezone(timedelta(hours=9))
SITE_URL = "https://smartjd824.github.io/trendline-lab/"
MKT = {"KOSPI": "🇰🇷 코스피", "KOSDAQ": "🇰🇷 코스닥", "US": "🇺🇸 미국", "CRYPTO": "🪙 코인"}
INDEX_OF = {"KOSPI": "^KS11", "KOSDAQ": "^KQ11", "US": "^GSPC"}
EXTRA_INDICES = ["^NDX", "^SOX", "^DJI", "GC=F"]  # 시장 날씨에 안 나온 주요 지수
MACRO = ["^VIX", "KRW=X", "^TNX"]
ORDER = ["KOSPI", "KOSDAQ", "US", "CRYPTO"]
ARROW = {"up": "↗", "flat": "→", "down": "↘"}


def e(x: Any) -> str:
    return html.escape(str(x), quote=False)


def _price(v: float, cur: str) -> str:
    if cur == "KRW":
        return f"{round(v):,}원"
    if abs(v) >= 100:
        return f"${v:,.0f}"
    if abs(v) >= 1:
        return f"${v:,.2f}"
    return f"${v:.4f}"


def _us_open_kst() -> str:
    dst = datetime.now(ZoneInfo("America/New_York")).utcoffset() == timedelta(hours=-4)
    return "22:30" if dst else "23:30"


def _when(mkt: str, session: str) -> str:
    if mkt in ("KOSPI", "KOSDAQ"):
        return "오늘 종가 동시호가(15:20~15:30) 또는 내일 09:00 시가" if session == "AFTERNOON" else "오늘 09:00 시가"
    if mkt == "US":
        return f"오늘 밤 {_us_open_kst()} 개장"
    return "지금 바로"


def _weather(regime_on: bool, above200: float) -> str:
    if not regime_on:
        return "🌧 약세(현금 대기)"
    return "☀️ 강세" if above200 >= 55 else "🌤 보통"


def _near_dist(x: dict) -> float:
    vals = [v for v in (x.get("dist_short_upper_pct"), x.get("dist_long_upper_pct")) if v is not None]
    return min(vals) if vals else 99.0


# ----------------------------------------------------------------------------- 내 보유종목
def load_holdings() -> list[dict]:
    """
    웹 '내 보유종목'의 백업 JSON({"holdings":[...]}).
      1순위: 환경변수 MY_HOLDINGS_JSON (GitHub Secrets — 비공개)
      2순위: data/my_holdings.json (내 컴퓨터, git에 안 올라감)
    """
    raw = os.environ.get("MY_HOLDINGS_JSON", "").strip()
    if not raw:
        p = Path(__file__).resolve().parent.parent / "data" / "my_holdings.json"
        raw = p.read_text(encoding="utf-8") if p.exists() else ""
    hs: list[dict] = []
    if raw:
        try:
            obj = json.loads(raw)
            hs = obj.get("holdings", obj) if isinstance(obj, dict) else obj
            hs = [h for h in hs if isinstance(h, dict) and h.get("symbol")]
        except Exception:
            hs = []
    # 3순위(합침): 텔레그램 /주식보유 로 등록한 것 — 선물 상태 파일에 봇 토큰으로 암호화돼 있음 (같은 종목이면 텔레그램 쪽 우선)
    tg_h = load_telegram_holdings()
    if tg_h:
        hs = [h for h in hs if h["symbol"] not in tg_h] + list(tg_h.values())
    return hs


def load_telegram_holdings() -> dict:
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    path = Path(os.environ.get("FUTURES_STATE_PATH", "futures_out/futures/state.json"))
    if not token or not path.exists():
        return {}
    try:
        from futures_engine.extras import decrypt
        st = json.loads(path.read_text(encoding="utf-8"))
        return decrypt(st.get("stocks_enc", ""), token) if st.get("stocks_enc") else {}
    except Exception:
        return {}


def holding_status(h: dict, it: dict) -> tuple[int, str, str, float]:
    """웹(app.js evaluateHoldingStatus)과 같은 규칙 + 20일선 기울기 꺾임. (경보단계, 아이콘라벨, 설명, 수익률%)"""
    avg = float(h.get("avgPrice") or 0) or it["close"]
    pnl = (it["close"] / avg - 1) * 100 if avg > 0 else 0.0
    tp = it.get("trade_plan") or {}
    cs = h.get("customStop")
    stop = float(cs) if cs not in (None, "", 0) else (tp.get("stop_loss") or avg * 0.92)
    target1 = tp.get("target_1") or avg * 1.18
    cur = it.get("currency", "USD")
    if it["close"] <= stop:
        return 3, "🔴 손절선 도달", f"손절가 {_price(stop, cur)} 하회", pnl
    if it.get("signal") == "SELL" or (not it.get("above_ma200", True) and not it.get("above_ma20", True)):
        why = it["reason"].split("] ", 1)[-1].split(" (")[0] if it.get("signal") == "SELL" else "200일선·20일선 모두 아래"
        return 3, "🔴 매도 점검", why, pnl
    slope = it.get("ma20_chg5_pct")
    if slope is not None and slope < -2.0:
        return 2, "🟠 주의", f"20일선이 5일간 {slope:.1f}% 꺾임", pnl
    if not it.get("above_ma20", True) and pnl < 0:
        return 2, "🟠 주의", "20일선 아래 + 손실 구간", pnl
    rsi = it.get("rsi14")
    if (it["close"] >= target1 and pnl >= 10) or (rsi is not None and rsi >= 76 and pnl >= 12):
        return 1, "🎯 익절 검토", f"1차 목표가 {_price(target1, cur)} 도달" if it["close"] >= target1 else f"과열(RSI {rsi:.0f})", pnl
    return 0, "🟢 유지", "추세 유지 중", pnl


# ----------------------------------------------------------------------------- 본문
def build_brief(scan: dict[str, Any], session: str = "AFTERNOON", holdings: list[dict] | None = None) -> tuple[str, str]:
    """(제목, 본문HTML). 본문은 이미 HTML 이스케이프됨."""
    holdings = load_holdings() if holdings is None else holdings
    markets = ["US", "CRYPTO"] if session == "MORNING" else ORDER
    now = datetime.now(KST)
    wd = "월화수목금토일"[now.weekday()]
    kind = "아침 리포트 (미국·코인)" if session == "MORNING" else "오후 리포트 (한국·종합)"
    title = f"📊 {now:%m/%d}({wd}) {kind}"

    rot = scan.get("rotation") or {}
    rmk = rot.get("markets", {})
    regime = scan.get("market_regime", {})
    idx = {x["symbol"]: x for x in scan.get("indices", [])}
    all_items = scan.get("items", [])
    by_sym = {x["symbol"]: x for x in all_items}
    items = [x for x in all_items if x["market"] in markets]

    # ---------- 내 보유종목 평가 ----------
    my_rows = []
    for h in holdings:
        it = by_sym.get(h["symbol"]) or idx.get(h["symbol"])
        if not it:
            continue
        lvl, lab, why, pnl = holding_status(h, it)
        my_rows.append((lvl, lab, why, pnl, it))
    my_rows.sort(key=lambda r: (-r[0], -r[3]))
    my_alerts = sum(1 for r in my_rows if r[0] >= 2)

    L = [f"<b>{e(title)}</b>", ""]

    # ---------- 1. 내 보유종목 (있을 때만) ----------
    if my_rows:
        L.append(f"<b>💼 내 보유종목</b>" + (f" — 🔔 점검 {my_alerts}건" if my_alerts else ""))
        for lvl, lab, why, pnl, it in my_rows:
            L.append(f"{lab} {e(it['name'])} {_price(it['close'], it.get('currency', 'USD'))} · 수익 {pl_pct(pnl)} — {e(why)}")
        L.append("")

    # ---------- 2. 지수 흐름 ----------
    L.append("<b>🌍 지수 흐름</b> <i>(%는 200일선 위 종목 비율)</i>")
    for m in ORDER:
        if m not in rmk:
            continue
        above = regime.get(m, {}).get("ma200_above_pct", 0.0)
        if m == "CRYPTO":
            x = by_sym.get("BTC-USD")
            ix = f"비트코인 {_price(x['close'], 'USD')} ({x['change_pct']:+.1f}%)" if x else ""
        else:
            x = idx.get(INDEX_OF[m])
            ix = f"{e(x['name'])} {x['close']:,.0f} ({x['change_pct']:+.1f}%) {ARROW.get(x['ma200_state'], '')}" if x else ""
        L.append(f"{MKT[m]} {_weather(rmk[m]['regime_on'], above)} · {ix} · {above:.0f}%")
    extra = [f"{e(idx[s_]['name'])} {idx[s_]['change_pct']:+.1f}%" for s_ in EXTRA_INDICES + MACRO if s_ in idx]
    if extra:
        L.append("  " + " · ".join(extra))
    L.append("")

    # ---------- 3. 전략 맞춤 순위 ----------
    L.append("<b>🎯 전략 맞춤 순위</b> <i>(지금 전략에 맞는 정도 · 10점 만점)</i>")
    for m in markets:
        top = sorted([x for x in items if x["market"] == m and x.get("fit_score", 0) >= 4],
                     key=lambda x: (-x.get("fit_score", 0), -x.get("upside_prob", 0)))[:5]
        if not top:
            L.append(f"{MKT[m]} 해당 종목 없음")
            continue
        L.append(f"{MKT[m]}")
        for i, x in enumerate(top, 1):
            tags = " · ".join(x.get("fit_tags", []))
            L.append(f"  {i}. {e(x['name'])} <b>{x['fit_score']}점</b> {_price(x['close'], x['currency'])} ({x['change_pct']:+.1f}%) — {e(tags)}")
    L.append("  <i>큰 흐름↑ +3 · 노란 선 돌파 +3 (바로 아래 +1) · 5&gt;20&gt;40 전환 +2 (정배열 +1) · 둘 다 +1 · 60선↑전환 +1 · 과열 −1</i>")
    L.append("")

    # ---------- 4. 강세 테마 상위 3 ----------
    th = scan.get("themes", [])[:3]
    if th:
        L.append("<b>🔥 강세 테마 상위 3</b>")
        for i, t in enumerate(th, 1):
            L.append(f"{i}. {e(t['label'])} — 상승추세 {t['ma200_ok_pct']:.0f}% · 돌파·임박 {t['BUY'] + t['NEAR']}종목")
        L.append("")

    L.append(f'🔗 <a href="{SITE_URL}">자세히 보기 (차트·전체 종목·내 보유종목)</a>')
    L.append("<i>※ 모의 투자 신호이며 투자 권유가 아닙니다.</i>")
    from backend.scanner import to_korean  # MA200 → 200일선 등 공용 한국어 용어

    return title, to_korean("\n".join(L))
