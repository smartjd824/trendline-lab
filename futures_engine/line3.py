"""📐 금 + 코인 상위 12개 '추세선 3개 다수결' 매수 모의 기록 (실제 주문·텔레그램 알림 없음).

규칙 (research_line_only · research_line_top)
- 짧은 선 100봉 · 중간 선 300봉 · 긴 선 600봉을 새 고점·저점이 확정될 때마다 다시 그림
  (저점선 = 가장 낮은 저점에서 시작해 그 뒤 저점을 모두 받치는 선, 고점선은 그 반대)
- 종가가 고점선을 봉 크기의 1/4 넘게 뚫으면 그 선은 '상승', 저점선을 그만큼 깨면 '하락'. 다음 돌파까지 그대로 둠
- 3개 중 2개 이상이 상승이면 보유, 아니면 쉼 (매도로는 들어가지 않음)
- 금 50% (1·2·4시간봉 똑같이) + 코인 50% (해마다 직전 90일 거래대금 상위 12개, 4시간봉, 똑같이)
- 크기: 하루 위험 1% ÷ 최근 60일 변동성, 최대 3배, 하루에 한 번만 바꿈
- 비용: 왕복 금 1.5bp · 코인 20bp, 금 선물 이월비용 연 3.7%

기록: 끝난 봉만 사용, 신호 봉 다음 봉 시가에 바꿨다고 봄. 한 번 기록한 봉은 다시 계산하지 않고, 실행이 빠지면 다음 실행 때 이어서 계산.
손익은 처음 원금 대비 %를 더한 값(복리 아님).
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import httpx
import numpy as np
import pandas as pd

KST = timezone(timedelta(hours=9))
SCALES = ((3, 100), (6, 300), (10, 600))     # (고점·저점 확정에 좌우 몇 봉, 선을 그리는 범위)
MARGIN, WARMUP, TOP_N = .25, 700, 12       # 처음 700봉은 선이 자리 잡을 때까지 쉼(새로 상장한 코인은 약 4달)
GOLD_TF = (1, 2, 4)
GOLD = dict(w=.5 / len(GOLD_TF), cost=1.5, carry=.037)
COIN = dict(w=.5 / TOP_N, cost=20., carry=0.)
BINANCE = "https://data-api.binance.vision/api/v3/"
NOT_COIN = set("USDC BUSD TUSD USDP PAX USDS DAI FDUSD UST USTC SUSD GUSD AEUR EURI USDSB EUR GBP AUD BKRW IDRT NGN RUB TRY UAH BRL ZAR XUSD USD1 USDE BFUSD PAXG XAUT WBTC WBETH BTCST BNSOL RLUSD U".split())
B_COINS = set("BNB ARB SHIB BB CKB DGB TRB YB PHB VIB MOB AMB".split())      # 이름이 B로 끝나는 진짜 코인. 나머지 …B 는 주식 토큰(NVDAB·TSLAB 등)이라 뺌
NAMES = dict(BTC="비트코인", ETH="이더리움", SOL="솔라나", XRP="리플", DOGE="도지", ADA="에이다", TRX="트론", LINK="체인링크", ZEC="지캐시", SUI="수이", AVAX="아발란체", LTC="라이트코인", BCH="비트코인캐시")


def low_pivots(l: np.ndarray, k: int) -> np.ndarray:
    """j번째 봉에서 막 확정된 저점의 자리(j-k). 없으면 -1."""
    n, out = len(l), np.full(len(l), -1)
    for j in range(2 * k, n):
        i = j - k
        if l[i] < l[i - k:i].min() and l[i] <= l[i + 1:j + 1].min():
            out[j] = i
    return out


def low_line(l: np.ndarray, piv: np.ndarray, width: int) -> tuple[np.ndarray, np.ndarray]:
    """봉마다 그 순간 그어져 있는 저점선의 (시작 자리, 기울기). 시작 자리가 -1이면 선 없음."""
    n = len(l)
    start, slope, buf = np.full(n, -1), np.zeros(n), []
    for j in range(n):
        new = piv[j] >= 0
        if new:
            buf.append(int(piv[j]))
        while buf and buf[0] < j - width:
            buf.pop(0)
            new = True
        if not new:
            if j:
                start[j], slope[j] = start[j - 1], slope[j - 1]
            continue
        if len(buf) < 2:
            continue
        p = min(range(len(buf)), key=lambda i: (l[buf[i]], -i))      # 가장 낮은 저점(같으면 나중 것)
        if p == len(buf) - 1:
            continue
        start[j] = buf[p]
        slope[j] = min((l[q] - l[buf[p]]) / (q - buf[p]) for q in buf[p + 1:])
    return start, slope


def breaks(c: np.ndarray, u: np.ndarray, start: np.ndarray, slope: np.ndarray, x: np.ndarray) -> np.ndarray:
    """저점선을 봉 크기의 MARGIN배 넘게 '막' 깬 봉."""
    at = np.arange(len(c))
    line = np.where(start >= 0, x[np.maximum(start, 0)] + slope * (at - start), np.nan)
    same = np.r_[False, (start[1:] == start[:-1]) & (slope[1:] == slope[:-1])]
    prev = np.r_[c[0], c[:-1]]
    with np.errstate(invalid="ignore"):
        return same & (line - c > MARGIN * u) & ((line - slope) - prev <= MARGIN * u)


def directions(z: pd.DataFrame) -> np.ndarray:
    """봉마다 세 선의 상태(+1 상승 · -1 하락 · 0 아직 돌파 없음). 끝난 봉까지의 값만 씀."""
    h, l, c = (z[k].to_numpy(float) for k in "hlc")
    pc = np.r_[c[0], c[:-1]]
    u = pd.Series(np.maximum(h - l, np.maximum(abs(h - pc), abs(l - pc)))).ewm(span=100, min_periods=50).mean().to_numpy()
    out = np.zeros((len(c), len(SCALES)), int)
    for s, (k, width) in enumerate(SCALES):
        dn = breaks(c, u, *low_line(l, low_pivots(l, k), width), l)
        up = breaks(-c, u, *low_line(-h, low_pivots(-h, k), width), -h)
        x = pd.Series(np.where(up, 1., np.where(dn, -1., np.nan)))
        out[:, s] = x.ffill().fillna(0).to_numpy(int)
    return out


def sizes(z: pd.DataFrame, day: np.ndarray) -> np.ndarray:
    per = max(1, round(len(z) / len(np.unique(day))))
    sd = z.c.pct_change().clip(-.2, .2).rolling(per * 60, min_periods=per * 20).std().to_numpy() * per ** .5
    size = pd.Series(np.where(sd > 0, np.minimum(.01 / np.where(sd > 0, sd, 1), 3.), 0.))
    d = pd.Series(day)
    return size.where(d != d.shift()).ffill().fillna(0).to_numpy()


def load_gold() -> dict[int, tuple]:
    import yfinance as yf
    h = yf.Ticker("GC=F").history(period="720d", interval="1h", auto_adjust=False, actions=False).dropna(subset=["Close"])
    h.index = h.index.tz_convert("UTC")
    h = h[(h[["Open", "High", "Low", "Close"]] > 0).all(axis=1)]
    hs, out = h.index.as_unit("s").asi8, {}
    for tf in GOLD_TF:
        z = h.resample(f"{tf}h", label="right", closed="left").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"}).dropna().set_axis(list("ohlc"), axis=1)
        zs = z.index.as_unit("s").asi8
        j = np.searchsorted(hs, zs)
        ok = j < len(hs)                                             # 다음 봉이 열린(=확실히 끝난) 봉만
        out[tf] = z[ok].set_axis(zs[ok]), h.Open.to_numpy()[j[ok]], z.index[ok].strftime("%Y-%m-%d").to_numpy()
    return out


def load_coin(code: str) -> tuple:
    from futures_engine.coin_engine import fetch
    d = fetch(code + "USDT", "4h", 3000)
    z = d[["open", "high", "low", "close"]].set_axis(list("ohlc"), axis=1).set_axis(d.ts_utc.to_numpy() + 4 * 3600)
    e = np.r_[d.open.to_numpy()[1:], np.nan]
    ok = np.isfinite(e) & d.complete.to_numpy()
    return z[ok], e[ok], pd.to_datetime(z.index[ok], unit="s").strftime("%Y-%m-%d").to_numpy()


def pick_coins() -> list[str]:
    """직전 90일 거래대금 상위 12개 (상장 60일 넘은 USDT 현물, 달러·금·주식 연동 토큰 제외)."""
    get = lambda path, **q: httpx.get(BINANCE + path, params=q, timeout=30).raise_for_status().json()  # noqa: E731
    live = {x["symbol"]: x["baseAsset"] for x in get("exchangeInfo", permissions="SPOT")["symbols"] if x["quoteAsset"] == "USDT" and x["status"] == "TRADING"}
    cand = sorted((x for x in get("ticker/24hr") if live.get(x["symbol"]) and is_coin(live[x["symbol"]])), key=lambda x: -float(x["quoteVolume"]))[:120]

    def value(sym: str) -> float:
        k = get("klines", symbol=sym, interval="1d", limit=91)[:-1]
        return sum(float(x[7]) for x in k) if len(k) >= 60 else 0.
    with ThreadPoolExecutor(6) as p:
        v = dict(zip([live[x["symbol"]] for x in cand], p.map(value, [x["symbol"] for x in cand])))
    top = sorted(v, key=v.get, reverse=True)[:TOP_N]
    if len(top) < TOP_N or not v[top[-1]]:
        raise ValueError("상위 코인을 고르지 못함")
    return top


def is_coin(base: str) -> bool:
    return base not in NOT_COIN and (not base.endswith("B") or base in B_COINS)


def add_day(book: dict, ts: int, v: float) -> None:
    d = datetime.fromtimestamp(ts, KST).strftime("%Y-%m-%d")
    book["days"][d] = round(book["days"].get(d, 0.) + v, 8)


def step(book: dict, key: str, a: dict, z: pd.DataFrame, e: np.ndarray, day: np.ndarray, active: bool = True) -> None:
    """지난번 뒤에 끝난 봉들의 손익을 더함. 처음이면 지금 상태에서 출발(살 때 비용만). active=False면 마지막 봉에서 모두 정리."""
    if not len(z):
        raise ValueError("시세가 비어 있음")
    end, dirs = z.index.to_numpy(), directions(z)
    pos = np.where((dirs > 0).sum(1) >= 2, sizes(z, day), 0.)
    pos[:WARMUP] = 0.
    if not active:
        pos[-1] = 0.
    s = book["legs"].get(key)
    if s is None:
        s = book["legs"][key] = dict(last=int(end[-1]), pnl=0., pos=0., n=0, start_kst=datetime.fromtimestamp(int(end[-1]), KST).strftime("%Y-%m-%d %H:%M"))
        new = [len(z) - 1]
    else:
        new = np.flatnonzero(end > s["last"])
        if s.pop("rejoin", False) and not s["pos"]:
            new = new[-1:]
        elif int(end[0]) > s["last"]:
            raise ValueError("시세가 지난 기록까지 이어지지 않음")
    for i in new:                                                    # 저장해 둔 가격·보유에서 이어 붙임
        v = 0.
        if s["pos"]:
            v += s["pos"] * (e[i] / s["open"] - 1 - a["carry"] * (end[i] - s["last"]) / 86400 / 365)
        v -= abs(pos[i] - s["pos"]) * a["cost"] / 2e4
        if (pos[i] > 0) != (s["pos"] > 0):
            s["n"] += 1
            s["since"] = int(end[i]) if pos[i] > 0 else None
            s["entry"] = float(e[i]) if pos[i] > 0 else None
        s.update(last=int(end[i]), open=float(e[i]), warm=bool(i < WARMUP), pos=float(pos[i]), pnl=round(s["pnl"] + float(v) * a["w"], 8), dirs=[int(x) for x in dirs[i]])
        add_day(book, int(end[i]), float(v) * a["w"])


def update(state: dict, now: float | None = None, gold=load_gold, coin=load_coin, pick=pick_coins) -> list[str]:
    """새 봉이 끝난 것만 시세를 받아 이어서 기록. 하나가 실패하면 그것만 건너뛰고 다음 실행에서 따라잡음."""
    now = now or time.time()
    book, errors = state.setdefault("paper_line3", dict(legs={}, days={}, coins=[], year=0)), []
    year = (datetime.fromtimestamp(now, timezone.utc) + timedelta(days=2)).year          # 새해 첫날 바로 쓰도록 이틀 먼저 고름
    if book["year"] != year:
        try:
            old, book["coins"], book["year"] = book["coins"], pick(), year
            for k in set(book["coins"]) - set(old):                  # 예전에 빠졌다 다시 들어온 코인: 쉬던 기간은 매매하지 않은 것으로
                if k in book["legs"]:
                    book["legs"][k]["rejoin"] = True
        except Exception as exc:  # noqa: BLE001
            errors.append(f"추세선 3개(코인 고르기): {str(exc)[:80]}")
    due = lambda key, hours: now >= book["legs"].get(key, {}).get("last", 0) + hours * 3600  # noqa: E731
    want = [tf for tf in GOLD_TF if due(f"GC{tf}", tf)]
    if want:
        try:
            g = gold()
            for tf in want:
                step(book, f"GC{tf}", GOLD, *g[tf])
        except Exception as exc:  # noqa: BLE001
            errors.append(f"추세선 3개(금): {str(exc)[:80]}")
    left = [k for k, s in book["legs"].items() if not k.startswith("GC") and k not in book["coins"] and s["pos"]]     # 올해 상위에서 빠진 코인은 정리
    for code in [*book["coins"], *left]:
        if not due(code, 4):
            continue
        try:
            step(book, code, COIN, *coin(code), active=code in book["coins"])
        except Exception as exc:  # noqa: BLE001
            errors.append(f"추세선 3개({code}): {str(exc)[:80]}")
    return errors


def summary(state: dict) -> dict | None:
    book = state.get("paper_line3")
    if not book or not book["legs"]:
        return None
    days = dict(sorted(book["days"].items()))
    cum = np.cumsum(list(days.values()))
    peak = np.maximum.accumulate(np.r_[0., cum])[1:]
    rows = []
    for key in [*(f"GC{tf}" for tf in GOLD_TF), *book["coins"], *(k for k in book["legs"] if not k.startswith("GC") and k not in book["coins"])]:
        s = book["legs"].get(key)
        if not s:
            continue
        is_gold = key.startswith("GC")
        a = GOLD if is_gold else COIN
        rows.append(dict(code=key, name=f"금 {key[2:]}시간봉" if is_gold else NAMES.get(key, key), icon="🥇" if is_gold else "🪙", price=float(f"{s['open']:.6g}"), dirs=s["dirs"],
                         size_pct=round(s["pos"] * a["w"] * 100, 1), pnl_pct=round(s["pnl"] * 100, 2), n=s["n"], warm=s["warm"], out=not is_gold and key not in book["coins"],
                         since_kst=datetime.fromtimestamp(s["since"], KST).strftime("%m-%d %H:%M") if s.get("since") else None,
                         move_pct=round((s["open"] / s["entry"] - 1) * 100, 2) if s.get("entry") else None))
    week = (datetime.now(KST) - timedelta(days=7)).strftime("%Y-%m-%d")
    grp = lambda gold: round(sum(s["pnl"] for k, s in book["legs"].items() if k.startswith("GC") == gold) * 100, 2)  # noqa: E731
    return dict(since=min(s["start_kst"] for s in book["legs"].values()), year=book["year"], total_pct=round(float(cum[-1]) * 100, 2), dd_pct=round(float((cum - peak).min()) * 100, 2),
                week_pct=round(sum(v for d, v in days.items() if d > week) * 100, 2), gold_pct=grp(True), coin_pct=grp(False), rows=rows,
                days=[[d, round(v * 100, 3)] for d, v in list(days.items())[-120:]])
