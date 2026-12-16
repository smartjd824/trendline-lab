"""새 아이디어 3가지 — 선물 일봉 25년 (나스닥·금·크루드). 수익은 원자산 % (레버리지 없이 1배) 기준, 비용 = 왕복 2틱.

1. 월말·월초: 매달 마지막 2거래일 ~ 다음 달 첫 3거래일만 보유 (그 밖엔 현금) — 그 기간 시작 전날 종가 매수, 끝날 종가 매도
2. 변동성 돌파: 오늘 고가 ≥ 시가 + k × 어제(고가−저가) 이면 그 가격에 매수 → 그날 종가 매도 (k = 0.3 / 0.5 / 0.7)
   + 거름망 변형: 종가 > 20일선일 때만 (전날 기준)
3. 금 ↔ 나스닥 갈아타기: 매달 말 최근 63거래일 수익률이 높은 쪽 1개 보유, 둘 다 마이너스면 현금 (다음 달 내내)
기간: 2001~12 · 2013~19 · 2020~ · 비교: 단순 보유 · 지금 일봉 돌파(20일 최고가/50일선)와 월별 상관
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import futures_engine.engine as E  # noqa: E402

ERAS = [("2001~12", "2001-01-01", "2013-01-01"), ("2013~19", "2013-01-01", "2020-01-01"), ("2020~", "2020-01-01", "2100-01-01")]


def st(r: pd.Series) -> str:
    out = []
    for nm, a, b in ERAS:
        x = r[(r.index >= a) & (r.index < b)]
        if len(x) < 20:
            continue
        yrs = len(x) / 252
        cagr = ((1 + x).prod() ** (1 / yrs) - 1) * 100
        sh = x.mean() / x.std() * np.sqrt(252) if x.std() > 0 else 0
        eq = (1 + x).cumprod()
        mdd = (eq / eq.cummax() - 1).min() * 100
        out.append(f"{nm} 연{cagr:+5.1f}% 샤프{sh:4.2f} 낙폭{mdd:4.0f}%")
    return " | ".join(out)


def load(spec) -> pd.DataFrame:
    d = E.yahoo_history(spec["symbol"], "max", "1d").iloc[:-1].reset_index(drop=True)
    d["date"] = pd.to_datetime(d["ts_utc"], unit="s").dt.normalize()
    d = d.set_index("date")
    return d[d.index >= "2000-10-01"]


def breakout_daily(d: pd.DataFrame, spec) -> pd.Series:
    """지금 일봉 돌파의 일별 수익(1배): 20일 최고가 돌파 다음 날 시가 매수 · 종가<50일선 다음 날 시가 매도."""
    c, o = d["close"], d["open"]
    hh = d["high"].rolling(20).max().shift(1)
    buy = (c > hh) & (c.shift(1) <= hh.shift(1))
    ma50 = c.rolling(50).mean()
    pos = np.zeros(len(d))
    holding = False
    for i in range(1, len(d)):
        if holding and c.iat[i - 1] < ma50.iat[i - 1]:
            holding = False
        elif not holding and buy.iat[i - 1]:
            holding = True
        pos[i] = holding
    r = c.pct_change().fillna(0)
    return pd.Series(pos, index=d.index) * r


def main() -> None:
    data = {s["code"]: (s, load(s)) for s in E.FUTURES}
    print("################ 1. 월말·월초 효과 ################")
    for code, (spec, d) in data.items():
        c = d["close"]
        r = c.pct_change().fillna(0)
        m = pd.Series(d.index.to_period("M"), index=d.index)
        pos_in_m = m.groupby(m).cumcount()
        n_in_m = m.map(m.value_counts())
        tom = (pos_in_m < 3) | (pos_in_m >= n_in_m - 2)          # 그날 수익이 '월초 3일 또는 월말 2일'에 속하면 보유
        cost = 2 * spec["tick"] / c                                   # 진입·청산 날에만 비용
        chg = tom.astype(int).diff().abs().fillna(0)
        rt = r * tom - chg * cost / 2
        rest = r * ~tom
        share = tom.mean() * 100
        print(f"  {code} (보유 {share:.0f}% 날짜)  월말·월초만: {st(rt)}")
        print(f"  {code}                 나머지 날만: {st(rest)}")
        print(f"  {code}                 단순 보유  : {st(r)}")
        bo = breakout_daily(d, spec)
        cm = pd.concat([rt.resample('ME').sum(), bo.resample('ME').sum()], axis=1).corr().iloc[0, 1]
        print(f"      일봉 돌파와 월별 상관 {cm:+.2f}")
    print("\n################ 2. 변동성 돌파 (하루짜리) ################")
    for code, (spec, d) in data.items():
        o, h, l, c = d["open"], d["high"], d["low"], d["close"]
        rng = (h - l).shift(1)
        ma20 = c.rolling(20).mean().shift(1)
        for k in (0.3, 0.5, 0.7):
            lvl = o + k * rng
            hit = h >= lvl
            entry = np.maximum(lvl, o)
            ret = ((c - entry - 2 * spec["tick"]) / entry).where(hit, 0.0).fillna(0)
            ret_f = ret.where(c.shift(1) > ma20, 0.0)
            n = int(hit.sum())
            print(f"  {code} k={k}: 1년 {n / (len(d) / 252):.0f}번 · 승률 {((ret > 0) & hit).sum() / max(n, 1) * 100:.0f}% · {st(ret)}")
            print(f"  {code} k={k} +20일선 위만: {st(ret_f)}")
    print("\n################ 3. 금 ↔ 나스닥 갈아타기 (매달) ################")
    nq, gc = data["NQ"][1]["close"], data["GC"][1]["close"]
    px = pd.concat([nq, gc], axis=1, keys=["NQ", "GC"]).dropna()
    r = px.pct_change().fillna(0)
    mom = px / px.shift(63) - 1
    month_end = px.index.to_series().groupby(px.index.to_period("M")).max()
    pick = pd.Series(index=px.index, dtype=object)
    cur = None
    for dt in px.index:
        pick[dt] = cur
        if dt in set(month_end.values):
            mm = mom.loc[dt]
            cur = None if mm.isna().any() or mm.max() <= 0 else mm.idxmax()
    rs = pd.Series([r.loc[dt, p] if p else 0.0 for dt, p in pick.items()], index=px.index)
    switches = (pick != pick.shift()).sum()
    rs -= (pick != pick.shift()).astype(float) * 0.0004
    print(f"  갈아타기 (1년 {switches / (len(px) / 252):.1f}번 바꿈): {st(rs)}")
    print(f"  나스닥 단순 보유: {st(r.NQ)}")
    print(f"  금 단순 보유    : {st(r.GC)}")
    print(f"  반반 보유       : {st(r.mean(axis=1))}")
    share = pick.value_counts(dropna=False, normalize=True) * 100
    print("  보유 비율: " + " · ".join(f"{k or '현금'} {v:.0f}%" for k, v in share.items()))


if __name__ == "__main__":
    main()
