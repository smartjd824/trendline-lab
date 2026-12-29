"""📈📐 주식 노란 선 전략 (1시간봉) — 미국 29 · 코스피 29 대표 종목 + KODEX 200 (야후 시세) · 참고 알림 + 운영 기록.

매수: 고점 3번+ 닿은 노란 하락선(좌우 12봉 · 최근 480봉) 위로 1시간봉 종가 마감
      & 일봉 큰 흐름 상승(50일선 > 200일선, 전날 마감 기준) & 1시간봉 정배열(5 > 25 > 75선) → 다음 봉 시가
매도: 사다리 10 → 30 → 60선 (한 번 올라간 단계 유지) 아래로 1시간봉 종가 마감 → 다음 봉 시가 · 비상 손절 4 ATR
근거 — 그 당시 거래대금 상위 150 코스피(종목 고르기로 부풀려지지 않게, research_kospi_1h_pit, 최근 2년 1시간봉):
      496번 승률 38% · 1회 +1.9% (앞 1년 +1.0 · 뒤 1년 +2.8) · 미국(S&P500 등 523 중 그 당시 상위 150, research_us_1h_star) 319번 1회 +0.9% (앞·뒤 모두 +0.9)
      ⭐는 미국·코스닥·선물·코인에선 효과가 없거나 엇갈려 코스피에만 표시 (research_us_1h_star · research_krx_1h_star · research_futures_star · research_coin_star)
      예전 숫자(코스피 +3.4%)는 지금 거래대금 상위로 고른 종목이라 부풀려졌던 값
텔레그램은 코스피 ⭐·⭐⭐만 (2026-12-29, research_recheck): ⭐ 192번 1회 +4.8% · 시장보다 +2.9%
      ⭐ 없는 코스피·미국은 시장 평균과 차이가 거의 없어(+0.6% · +0.2%) 알림을 끄고 사이트 기록만 남김
비용: 미국 한쪽 0.1% · 한국 0.25% (사이트 매매 비용)
⭐ 강한 돌파 (코스피만) — research_kospi_star: 앞 1년으로 기준을 정하고 뒤 1년으로 확인
   1시간봉 RSI14 > 66 & 1년 고점에서 18% 안(일봉, 전날) & 종가가 1시간봉 60선보다 2.8 ATR 이상 위
   → 신호의 37% · 승률 45% · 1회 +4.5% (앞 +2.7 / 뒤 +6.5) vs 나머지 +0.3%
⭐⭐ ⭐ + (코스피 지수 20일 +3% 이상 또는 일봉 60선 상승 전환) → 신호의 24% · 1회 +5.8% (앞 +4.0 / 뒤 +7.2)
   (예전 ⭐ 초기 돌파 · ⭐⭐ RSI 다이버전스는 그 당시 종목으로는 효과가 반대로 나와 뺌)
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd

from futures_engine.engine import KST_OFFSET, major_down_line

US = [("AAPL", "애플"), ("AMAT", "어플라이드 머티어리얼즈"), ("AMD", "AMD"), ("AMZN", "아마존"), ("ASML", "ASML"), ("AVGO", "브로드컴"),
      ("BE", "블룸에너지"), ("BRK-B", "버크셔 해서웨이"), ("COST", "코스트코"), ("CRWD", "크라우드스트라이크"), ("GOOGL", "알파벳(구글)"),
      ("INTC", "인텔"), ("JPM", "JP모건"), ("LLY", "일라이릴리"), ("LRCX", "램리서치"), ("META", "메타"), ("MRVL", "마벨 테크놀로지"),
      ("MSFT", "마이크로소프트"), ("MSTR", "스트래티지(MSTR)"), ("MU", "마이크론"), ("NFLX", "넷플릭스"), ("NVDA", "엔비디아"), ("ORCL", "오라클"),
      ("PANW", "팔로알토 네트웍스"), ("PLTR", "팔란티어"), ("TSLA", "테슬라"), ("TSM", "TSMC"), ("V", "비자"), ("WMT", "월마트")]
KR = [("000270.KS", "기아"), ("000660.KS", "SK하이닉스"), ("005380.KS", "현대차"), ("005930.KS", "삼성전자"), ("006400.KS", "삼성SDI"),
      ("007660.KS", "이수페타시스"), ("009150.KS", "삼성전기"), ("009830.KS", "한화솔루션"), ("010120.KS", "LS ELECTRIC"), ("012330.KS", "현대모비스"),
      ("012450.KS", "한화에어로스페이스"), ("028260.KS", "삼성물산"), ("032830.KS", "삼성생명"), ("034020.KS", "두산에너빌리티"), ("034730.KS", "SK"),
      ("035420.KS", "NAVER"), ("042700.KS", "한미반도체"), ("055550.KS", "신한지주"), ("066570.KS", "LG전자"), ("068270.KS", "셀트리온"),
      ("086790.KS", "하나금융지주"), ("096770.KS", "SK이노베이션"), ("105560.KS", "KB금융"), ("207940.KS", "삼성바이오로직스"),
      ("267260.KS", "HD현대일렉트릭"), ("298040.KS", "효성중공업"), ("329180.KS", "HD현대중공업"), ("373220.KS", "LG에너지솔루션"), ("402340.KS", "SK스퀘어"),
      ("069500.KS", "KODEX 200")]      # 코스피 지수 ETF (research_index_combo: 지수 중 코스피가 모든 조합에서 가장 좋았음 · 3배 KORU 대신 1배)
LADDER, ALIGN = (10, 30, 60), (5, 25, 75)
STOP_ATR = 4.0
COST = {"US": 0.001, "KR": 0.0025}
RULE = ("1시간봉: 고점 3번+ 닿은 노란 하락선 위로 종가 마감 + 일봉 큰 흐름 상승(50>200) + 1시간봉 정배열(5>25>75) → 다음 봉 시가 매수 · "
        "사다리 10→30→60선 매도 · 비상 손절 4 ATR (최근 2년 시험: 미국 1회 +2.2% · 코스피 +3.4%, 승률 40% 안팎)")


def _rsi(c: np.ndarray, n: int = 14) -> np.ndarray:
    d = pd.Series(c).diff()
    g = d.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    l_ = (-d).clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    return (100 - 100 / (1 + g / l_.replace(0, np.nan))).fillna(100).to_numpy()


def bull_divergence(l: np.ndarray, c: np.ndarray, K: int = 3, lo: int = 5, hi: int = 60) -> np.ndarray:
    """RSI 상승 다이버전스: 가격 저점이 직전 저점(5~60봉 전)보다 낮은데 RSI 저점은 높음 — 바닥 오른쪽 K봉 지나 확인된 봉에 표시."""
    r = _rsi(c)
    n = len(c)
    out = np.zeros(n, bool)
    lmin = pd.Series(l).rolling(2 * K + 1, center=True).min().to_numpy()
    prev = None
    for j in np.flatnonzero(l == lmin):
        if j + K >= n or not np.isfinite(r[j]):
            continue
        if prev is not None and lo <= j - prev <= hi and np.isfinite(r[prev]) and l[j] < l[prev] and r[j] > r[prev]:
            out[j + K] = True
        prev = j
    return out


def _flat(df: pd.DataFrame, sym: str) -> pd.DataFrame:
    if isinstance(df.columns, pd.MultiIndex):
        lv0 = df.columns.get_level_values(0)
        df = df[sym] if sym in lv0 else df.xs(sym, axis=1, level=1)
    return df.dropna(subset=["Open", "High", "Low", "Close"])


def fetch(symbols: list[str]) -> tuple[dict, dict]:
    import yfinance as yf
    h = yf.download(symbols, period="365d", interval="1h", group_by="ticker", auto_adjust=True, progress=False, threads=True)
    d = yf.download(symbols, period="2y", interval="1d", group_by="ticker", auto_adjust=True, progress=False, threads=True)
    hours, days = {}, {}
    for s in symbols:
        try:
            hours[s], days[s] = _flat(h, s), _flat(d, s)
        except Exception:  # noqa: BLE001
            pass
    return hours, days


def analyze(sym: str, name: str, mkt: str, hdf: pd.DataFrame, ddf: pd.DataFrame, kospi: pd.Series | None = None) -> dict[str, Any]:
    ts_all = hdf.index.tz_convert("UTC").as_unit("s").astype("int64").to_numpy()
    done = ts_all + 3600 <= time.time()                     # 끝난 1시간봉만 (장 마지막 30분 봉은 30분 늦게 반영)
    d = hdf[done]
    ts = ts_all[done]
    o, h, l, c = (d[k].to_numpy(float) for k in ("Open", "High", "Low", "Close"))
    pc = np.r_[np.nan, c[:-1]]
    tr = np.fmax(np.fmax(h - l, np.abs(h - pc)), np.abs(l - pc))
    atr = pd.Series(tr).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean().to_numpy()
    dv, dt, da, _ = major_down_line(h, c, atr)
    cs = pd.Series(c)
    al_m = [cs.rolling(w).mean().to_numpy() for w in ALIGN]
    m40, m60 = cs.rolling(40).mean().to_numpy(), cs.rolling(60).mean().to_numpy()
    lines = [cs.rolling(w).mean().to_numpy() for w in LADDER]
    dc = pd.Series(ddf["Close"].to_numpy(float), index=ddf.index.tz_localize(None).normalize() if ddf.index.tz is not None else ddf.index.normalize())
    regd = (dc.rolling(50).mean() > dc.rolling(200).mean()).shift(1)
    day = pd.to_datetime(ts + (9 * 3600 if mkt == "KR" else -5 * 3600), unit="s").normalize()
    reg = regd.reindex(day, method="ffill").fillna(False).to_numpy(bool)
    with np.errstate(invalid="ignore"):
        aligned = np.nan_to_num(((al_m[0] > al_m[1]) & (al_m[1] > al_m[2])).astype(float)).astype(bool)
        brk = np.nan_to_num(((c > dv) & (pc <= np.r_[np.nan, dv[:-1]]) & (dt >= 3)).astype(float)).astype(bool)
        mid_aligned = np.nan_to_num(((al_m[0] > m40) & (m40 > m60)).astype(float)).astype(bool)      # 5>40>60 정배열 (⭐ 아님)
    buy = brk & reg & aligned
    # ⭐ 강한 돌파 · ⭐⭐ (코스피만 · 미국은 검증 전이라 표시 안 함)
    r14 = _rsi(c)
    dh = pd.Series(ddf["High"].to_numpy(float), index=dc.index)
    hi = ((dc / dh.rolling(250, min_periods=120).max() - 1) * 100).shift(1).reindex(day, method="ffill").to_numpy()
    dm60 = dc.rolling(60).mean()
    s60 = dm60 / dm60.shift(5) - 1
    d60t = ((s60 > 0) & (s60 < 0).rolling(21, min_periods=1).max().astype(bool)).shift(1).reindex(day, method="ffill").fillna(False).to_numpy(bool)
    i20 = (kospi.pct_change(20) * 100).shift(1).reindex(day, method="ffill").to_numpy() if kospi is not None else np.full(len(c), np.nan)
    with np.errstate(invalid="ignore"):
        star_a = np.nan_to_num(((r14 > 65.9) & (hi > -18.3) & ((c - m60) / atr > 2.78)).astype(float)).astype(bool) & (mkt == "KR")
        star_b = star_a & (np.nan_to_num(i20 >= 3.01).astype(bool) | d60t)
    kst = pd.to_datetime(ts + KST_OFFSET, unit="s").strftime("%m-%d %H:%M").tolist()
    dec = 2 if mkt == "US" else 0
    cost = COST[mkt]
    events, trades = [], []

    def ev(i, kind, text, price, **kw):
        events.append(dict(ts=int(ts[i]), bar_kst=kst[i], kind="K_" + kind, text=text, price=round(float(price), dec), strategy="주식추세선", **kw))

    pos, pend_buy, pend_sell, was_near = None, None, False, False
    for i in range(500, len(c)):
        if pos is None:
            if pend_buy is not None:
                a = atr[pend_buy]
                pos = dict(entry=o[i], ei=i, entry_ts=int(ts[i]), stop=o[i] - STOP_ATR * a, stage=0, star=bool(star_a[pend_buy]), star2=bool(star_b[pend_buy]))
                pend_buy, was_near = None, False
            elif buy[i] and np.isfinite(atr[i]):
                pend_buy = i
                a_ = da[i]
                star = bool(star_a[i])
                star2 = bool(star_b[i])
                ev(i, "BUY", ("⭐⭐ 강한 돌파 + 시장 좋음 · " if star2 else "⭐ 강한 돌파 · " if star else "") + f"노란 하락선({dv[i]:,.{dec}f} · {kst[a_]} 꼭지에서 시작 · 고점 {dt[i]}번 닿음) 위로 1시간봉 마감 + 일봉 큰 흐름 상승 + 정배열(5>25>75) "
                             f"→ 다음 봉 시가 매수 (사다리 10→30→60선 매도 · 비상 손절 {c[i] - STOP_ATR * atr[i]:,.{dec}f})", c[i], star=star, star2=star2)
            continue
        p = pos
        own = dict(star=p["star"], star2=p["star2"], entry_ts=p["entry_ts"])      # 매도 알림도 ⭐로 산 것인지 알 수 있게
        if pend_sell:
            p["exit"], p["xi"] = o[i], i
            pend_sell = False
        elif (i > p["ei"] and o[i] <= p["stop"]) or l[i] <= p["stop"]:
            px = o[i] if (i > p["ei"] and o[i] <= p["stop"]) else p["stop"]
            p["exit"], p["xi"] = px, i
            ev(i, "STOP", f"비상 손절선({p['stop']:,.{dec}f}) 도달 → 정리", px, **own)
        else:
            st = 0
            while st + 1 < len(lines) and lines[st][i] >= lines[st + 1][i]:
                st += 1
            p["stage"] = max(p["stage"], st)
            ln = lines[p["stage"]][i]
            if np.isfinite(ln) and c[i] < ln:
                pend_sell = True
                ev(i, "SELL", f"종가가 사다리 매도선({LADDER[p['stage']]}선 {ln:,.{dec}f}) 아래 → 다음 봉 시가 매도", c[i], **own)
            else:
                nr = np.isfinite(ln) and (c[i] - ln) / atr[i] <= 0.3 and c[i] < pc[i]
                if nr and not was_near:
                    ev(i, "SELL_NEAR", f"가격이 사다리 매도선({LADDER[p['stage']]}선 {ln:,.{dec}f}) 바로 위까지 내려옴 → 아래로 마감하면 매도", c[i], **own)
                was_near = bool(nr)
        if "exit" in p:
            trades.append(dict(entry_ts=p["entry_ts"], exit_ts=int(ts[p["xi"]]), entry=p["entry"], exit=p["exit"],
                               ret_pct=(p["exit"] / p["entry"] - 1 - 2 * cost) * 100, star=p["star"], star2=p["star2"]))
            pos = None
    last = len(c) - 1
    price = float(hdf["Close"].iat[-1])
    if pos is not None:
        ln = lines[pos["stage"]][last]
        state = dict(status="보유", entry=round(pos["entry"], dec), entry_kst=kst[pos["ei"]], stop=round(pos["stop"], dec),
                     stage=f"{LADDER[pos['stage']]}선", line=round(float(ln), dec) if np.isfinite(ln) else None,
                     pnl_pct=round((price / pos["entry"] - 1) * 100, 2), pending=pend_sell, star=pos["star"], star2=pos["star2"])
    elif pend_buy is not None:
        state = dict(status="매수 신호", note="다음 봉 시가 매수 예정", ref=round(c[pend_buy], dec))
    else:
        state = dict(status="없음", regime_up=bool(reg[last]), aligned=bool(aligned[last]), touches=int(dt[last]),
                     line=round(float(dv[last]), dec) if np.isfinite(dv[last]) else None,
                     dist_pct=round((c[last] / dv[last] - 1) * 100, 2) if np.isfinite(dv[last]) else None)
    rr = np.array([t["ret_pct"] for t in trades])
    rs = np.array([t["ret_pct"] for t in trades if t["star"]])
    rs2 = np.array([t["ret_pct"] for t in trades if t["star2"]])
    bt = dict(n=len(rr), win=int((rr > 0).sum()), ret_sum=round(float(rr.sum()), 1),
              star_n=len(rs), star_win=int((rs > 0).sum()), star_ret_sum=round(float(rs.sum()), 1),
              star2_n=len(rs2), star2_win=int((rs2 > 0).sum()), star2_ret_sum=round(float(rs2.sum()), 1),
              since=pd.to_datetime(ts[500] + KST_OFFSET, unit="s").strftime("%Y-%m-%d") if len(ts) > 500 else None)
    return dict(symbol=sym, code=sym.replace(".KS", ""), name=name, market=mkt, icon="🇺🇸" if mkt == "US" else "🇰🇷", micro="주식",
                price=round(price, dec), time_kst=kst[last] if len(kst) else "", state=state, backtest=bt,
                recent_events=events[-5:][::-1], _events=events, _trades=trades)


def scan() -> list[dict]:
    syms = [s for s, _ in US + KR]
    names = dict(US + KR)
    hours, days = fetch(syms)
    try:
        import yfinance as yf
        k = yf.download("^KS11", period="2y", interval="1d", auto_adjust=True, progress=False)
        k.columns = [q[0] if isinstance(q, tuple) else q for q in k.columns]
        kospi = pd.Series(k["Close"].to_numpy(float), index=(k.index.tz_localize(None) if k.index.tz is not None else k.index).normalize())
    except Exception:  # noqa: BLE001 — 지수 실패해도 ⭐(강한 돌파)는 표시, ⭐⭐만 일봉 60선 전환으로
        kospi = None
    out = []
    for s in syms:
        mkt = "KR" if s.endswith(".KS") else "US"
        try:
            if s not in hours or len(hours[s]) < 600 or s not in days or len(days[s]) < 210:
                raise ValueError("시세 부족")
            out.append(analyze(s, names[s], mkt, hours[s], days[s], kospi))
        except Exception as exc:  # noqa: BLE001
            out.append(dict(symbol=s, code=s.replace(".KS", ""), name=names[s], market=mkt, icon="🇺🇸" if mkt == "US" else "🇰🇷",
                            error=str(exc), _events=[], _trades=[]))
    return out
