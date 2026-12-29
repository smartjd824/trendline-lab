"""📒 코스피 15>50 돌파 모의 계좌 (텔레그램 알림 없음) — 지금 알림만 쓰는 계좌와 나란히 기록해 비교.

새 조건 (research_onex · x1550_feat · x1550_test · x1550_acct, 2005~2026, 왕복 비용 0.5% 뺌)
  거래대금 1~300위 + 15일선이 50일선 위로 돌파 + 200일선 상승(1달·2달 전보다 높음) 또는 평평(1달 ±2% · 2달 ±3%)
  + 종가가 1년 최고가의 90% 이상 + 최근 60일 하루 +10% 넘는 급등 없음 + 하루 움직임(ATR14/종가) 3% 이상
  → 다음 날 시가 매수 · 종가가 산 뒤 최고 종가(또는 산 값)보다 20% 넘게 밀리면 다음 날 시가 매도 · 최대 250거래일
  1,344번 승률 45% · 1번당 +9.8% · 시장보다 +4.7% (2005~12 +6.2 · 2013~19 +3.2 · 2020~ +4.2). 코스닥에 그대로 써도 시장보다 +5.3%
  조건 없는 15>50은 시장보다 +1.0%뿐. RSI·MACD·거래대금은 더해도 나아지지 않아 넣지 않음
  📐 고점을 이은 내림 추세선(앞뒤 20일 고점 두 개)을 20일 안에 돌파한 신호는 시장보다 +6.2%(코스닥 +9.6%)로 더 좋았지만 164번뿐이라 조건에는 넣지 않고 표시만 남김
계좌 (20칸, 한 칸 = 자산의 1/20, 과거 연수익/최대 손실): ① 지금 알림만 +16.5%/-36% · ② 지금 알림 10칸 + 새 조건 10칸 +18.2%/-32%
칸보다 신호가 많으면 종목코드·날짜로 정한 무작위 순서로 고름(시험과 같게). 처음 실행한 날부터 기록하고, 실행이 빠져도 이어서 처리.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from futures_engine import long_engine as L

FILE = Path("track/cross_paper.json")
TOP, NEAR, ATR, JUMP, GAP, STOP, HOLD = 300, .90, .03, .10, 20, .20, 250
SLOTS, COST = 20, .0025          # COST = 한쪽 비용
ACCOUNTS = {"now": {"old": 20}, "mix": {"old": 10, "new": 10}}
NEED = 330                       # 200일선의 42일 전 값과 1년 고점에 필요한 봉 수


def signals(p: dict[str, pd.DataFrame], rank: pd.DataFrame) -> pd.DataFrame:
    """새 조건의 신호 (날짜×종목)."""
    c = p["close"].ffill()
    h, low = p["high"].fillna(c), p["low"].fillna(c)
    pc, m = c.shift(), {k: c.rolling(k).mean() for k in (15, 50, 200)}
    a, b = m[200] / m[200].shift(21) - 1, m[200] / m[200].shift(42) - 1
    trend = ((a > 0) & (b > 0)) | ((a.abs() <= .02) & (b.abs() <= .03))
    cross = (m[15] > m[50]) & (m[15].shift() <= m[50].shift())
    atr = np.fmax(h - low, np.fmax((h - pc).abs(), (low - pc).abs())).ewm(alpha=1 / 14, min_periods=14).mean() / c
    calm = (c.pct_change(fill_method=None) > JUMP).rolling(60).sum() == 0
    e = cross & trend & (c >= NEAR * h.rolling(250, min_periods=200).max()) & calm & (atr >= ATR) & (rank <= TOP) & p["close"].notna()
    return e & ~(e.shift(1, fill_value=False).rolling(GAP, min_periods=1).max() > 0)


def broke_line(p: dict[str, pd.DataFrame], sym: str, day: str) -> bool:
    """📐 최근 고점 두 개를 이은 내림 추세선을 20일 안에 아래에서 위로 돌파했고 지금도 위인가."""
    c = p["close"][sym].loc[p["close"][sym].first_valid_index():day].ffill()
    line = -L.support_line(-p["high"][sym].loc[c.index].fillna(c).to_numpy(float))
    up, has = c.to_numpy(float) > line, np.isfinite(line)
    hit = np.flatnonzero(up[1:] & has[1:] & has[:-1] & ~up[:-1]) + 1
    return bool(has[-1] and up[-1] and len(hit) and len(c) - 1 - hit[-1] <= 20)


def _order(day: str, code: str) -> str:
    return hashlib.md5(f"{day}{code}".encode()).hexdigest()


def _new_book(day: str) -> dict:
    return dict(since=day, last=day, queue=[], signals={"old": 0, "new": 0}, acc={k: dict(cash=1.0, eq=1.0, peak=1.0, mdd=0.0, pos=[], trades=[]) for k in ACCOUNTS}, curve=[[day, 1.0, 1.0]])


def step(book: dict, p: dict[str, pd.DataFrame], s: dict[str, pd.DataFrame], names: dict[str, str], new: pd.DataFrame | None = None, sells=None) -> dict:
    """끝난 일봉까지 하루씩 처리. 값은 전날 종가 대비 비율로 이어 가서, 배당·분할로 지난 가격이 다시 맞춰져도 어긋나지 않음."""
    days = p["close"].index
    if len(days) < NEED:
        return book
    new = signals(p, s["rank"]) if new is None else new
    if not book:
        book = _new_book(days[-1])
        first = len(days) - 1        # 처음 날은 신호만 받아 두고 다음 날부터 삼
    else:
        first = None
    cl, op = p["close"].ffill(), p["open"]
    col = {x: i for i, x in enumerate(cl.columns)}
    C, O = cl.to_numpy(float), op.to_numpy(float)
    old = (s["event"] & (s["stable"] | s["big"])).to_numpy()
    nw = new.to_numpy()
    cache: dict[str, pd.Series] = {}

    def old_sell(sym: str, day: str) -> bool:
        if sells is not None:
            return bool(sells(sym, day))
        if sym not in cache:
            cache[sym] = L.sell_table(p, sym).sell
        return bool(cache[sym].get(day, False))

    def queue(i: int) -> list:
        got = [[cl.columns[j], k] for k, m in (("old", old), ("new", nw)) for j in np.flatnonzero(m[i])]
        for _, k in got:
            book["signals"][k] += 1
        got = [x + [x[1] == "new" and broke_line(p, x[0], days[i])] for x in got]
        return sorted(got, key=lambda x: _order(days[i], x[0] + x[1]))

    if first is not None:
        book["queue"] = queue(first)
        return book
    for i in range(1, len(days)):
        day = days[i]
        if day <= book["last"]:
            continue
        for name, limit in ACCOUNTS.items():
            A = book["acc"][name]
            keep = []
            for q in A["pos"]:                       # 어제 매도 신호 → 오늘 시가에 팜 (거래정지면 열릴 때까지 기다림)
                j = col.get(q["sym"])
                if q.get("out") and j is not None and O[i, j] > 0 and C[i - 1, j] > 0:
                    v = q["val"] * O[i, j] / C[i - 1, j]
                    A["cash"] += v * (1 - COST)
                    A["trades"].append(dict(sym=q["sym"], name=q["name"], kind=q["kind"], tl=q.get("tl", False), day=q["day"], exit_day=day, ret=round(q["up"] * O[i, j] / C[i - 1, j] * (1 - COST) ** 2 - 1, 5)))
                else:
                    keep.append(q)
            A["pos"], base = keep, A["eq"]
            for sym, kind, *tl in book["queue"]:     # 어제 신호 → 오늘 시가에 삼
                j = col.get(sym)
                if kind not in limit or j is None or not O[i, j] > 0 or len(A["pos"]) >= SLOTS or sum(q["kind"] == kind for q in A["pos"]) >= limit[kind] or any(q["sym"] == sym for q in A["pos"]):
                    continue
                amt = min(A["cash"], base / SLOTS)
                if amt < base / SLOTS * .3:
                    continue
                A["cash"] -= amt
                A["pos"].append(dict(sym=sym, name=names.get(sym, sym), kind=kind, day=day, val=amt * (1 - COST), up=1.0, pk=1.0, bars=0, tl=bool(tl and tl[0]), fresh=True))
            for q in A["pos"]:
                j = col.get(q["sym"])
                if j is not None and C[i, j] > 0:
                    f = C[i, j] / (O[i, j] if q.get("fresh") else C[i - 1, j])
                    if np.isfinite(f):
                        q["val"] *= f
                        q["up"] *= f
                        q["pk"] = max(q["pk"], q["up"])
                q.pop("fresh", None)
                q["bars"] += 1
                if not q.get("out") and j is not None and (old_sell(q["sym"], day) and q["day"] <= day if q["kind"] == "old" else q["up"] < q["pk"] * (1 - STOP) or q["bars"] >= HOLD):
                    q["out"] = day
            A["eq"] = A["cash"] + sum(q["val"] for q in A["pos"])
            A["peak"] = max(A["peak"], A["eq"])
            A["mdd"] = min(A["mdd"], A["eq"] / A["peak"] - 1)
        book["queue"], book["last"] = queue(i), day
        book["curve"].append([day] + [round(book["acc"][k]["eq"], 5) for k in ACCOUNTS])
    return book


def load(path: Path = FILE) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def update(p: dict, s: dict, names: dict[str, str], path: Path = FILE, save: bool = True) -> dict:
    book = step(load(path), p, s, names)
    if save and book:
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(book, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    return book


def summary(book: dict) -> dict | None:
    if not book:
        return None
    cv = book["curve"]
    week = [x for x in cv if x[0] <= (pd.Timestamp(cv[-1][0]) - pd.Timedelta(days=7)).strftime("%Y-%m-%d")]
    ref = week[-1] if week else cv[0]
    out = dict(since=book["since"], last=book["last"], signals=book["signals"], days=len(cv) - 1)
    for k, name in enumerate(ACCOUNTS, 1):
        A = book["acc"][name]
        out[name] = dict(total_pct=round((A["eq"] - 1) * 100, 2), week_pct=round((A["eq"] / ref[k] - 1) * 100, 2), mdd_pct=round(A["mdd"] * 100, 1), held=len(A["pos"]), held_new=sum(q["kind"] == "new" for q in A["pos"]),
                         n=len(A["trades"]), win=sum(t["ret"] > 0 for t in A["trades"]))
    return out
