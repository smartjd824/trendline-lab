"""선물 1분봉: 지금까지 이야기한 모든 매수·매도 규칙 비교 → 앞 절반으로 고르고 뒤 절반에서 가상 매매 검증.

자료: 야후 1분봉 최근 ~30일 (7일씩 나눠 받기) + futures-data 브랜치에 쌓아 둔 1분봉, 월물 교체 보정
체결: 신호 봉 종가 판단 → 다음 봉 시가, 처음 손절 1.5 ATR (손절 우선·갭은 시가), 비용 = 미끄러짐 1틱씩(+손절 1틱) + 수수료
"""

from __future__ import annotations

import io
import itertools
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from futures_engine.engine import FUTURES, apply_rolls, detect_rolls, fit_line, yahoo_history  # noqa: E402

CACHE = ROOT / "research_out" / "m1"
RAW_BASE = "https://raw.githubusercontent.com/smartjd824/trendline-lab/futures-data/futures/store/continuous"

ENTRIES = ["기울기 전환(지금)", "기울기+ADX<25", "골든크로스 임박", "골든크로스 발생", "정배열 5>20>40",
           "200근처+5>40>20", "추세선 돌파", "RSI 과매도 반등", "숏: 20↘60 데드크로스"]
EXITS = ["기울기 꺾임", "반반(기울기+200선)", "20선 3봉 이탈", "50선 2봉 이탈", "2R 익절", "ATR3 추적"]
SESS = ["하루 종일", "미국 정규장"]


def fetch_1m(sym: str) -> pd.DataFrame:
    CACHE.mkdir(parents=True, exist_ok=True)
    p = CACHE / f"{sym.replace('=', '_')}.csv"
    if p.exists() and time.time() - p.stat().st_mtime < 6 * 3600:
        return pd.read_csv(p)
    parts = []
    end = datetime.now(timezone.utc)
    for k in range(5):   # 7일씩 거꾸로 약 30일
        s, e = end - timedelta(days=7 * (k + 1) - 0.01), end - timedelta(days=7 * k)
        try:
            d = yf.Ticker(sym).history(start=s, end=e, interval="1m", auto_adjust=False, actions=False)
        except Exception:
            d = pd.DataFrame()
        if d is not None and not d.empty:
            idx = pd.DatetimeIndex(d.index).tz_convert("UTC")
            parts.append(pd.DataFrame({"ts_utc": idx.as_unit("s").asi8, **{c: d[c.capitalize()].to_numpy(float) for c in ("open", "high", "low", "close")},
                                       "volume": d["Volume"].to_numpy(float)}))
    try:   # 쌓아 둔 1분봉
        import urllib.request
        raw = urllib.request.urlopen(f"{RAW_BASE}/{sym.replace('=', '_')}_1m.csv.gz", timeout=30).read()
        parts.append(pd.read_csv(io.BytesIO(raw), compression="gzip"))
    except Exception:
        pass
    df = pd.concat(parts).drop_duplicates("ts_utc", keep="last").sort_values("ts_utc").reset_index(drop=True)
    df = df[(df["open"] > 0) & (df["close"] > 0)].iloc[:-1]
    df.to_csv(p, index=False)
    return df


def feats(df: pd.DataFrame) -> dict:
    c = df["close"].astype(float)
    F = {k: df[k].to_numpy(float) for k in ("open", "high", "low", "close")}
    for w in (5, 20, 40, 50, 60, 200):
        F[f"ma{w}"] = c.rolling(w, min_periods=w).mean().to_numpy()
    h, l = df["high"], df["low"]
    pc = c.shift(1)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    F["atr"] = tr.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean().to_numpy()
    d = c.diff()
    g = d.clip(lower=0).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    l_ = (-d).clip(lower=0).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    F["rsi"] = (100 - 100 / (1 + g / l_.replace(0, np.nan))).fillna(100).to_numpy()
    m20, m200 = F["ma20"], F["ma200"]
    F["s20"] = (m20 - np.r_[np.full(3, np.nan), m20[:-3]]) / F["atr"]
    F["m200chg"] = (m200 / np.r_[np.full(10, np.nan), m200[:-10]] - 1) * 100
    up, dn = h.diff(), -l.diff()
    pdm = np.where((up > dn) & (up > 0), up, 0.0)
    ndm = np.where((dn > up) & (dn > 0), dn, 0.0)
    atr_s = pd.Series(F["atr"])
    pdi = 100 * pd.Series(pdm).ewm(alpha=1 / 14, adjust=False).mean() / atr_s
    ndi = 100 * pd.Series(ndm).ewm(alpha=1 / 14, adjust=False).mean() / atr_s
    F["adx"] = (100 * (pdi - ndi).abs() / (pdi + ndi)).ewm(alpha=1 / 14, adjust=False).mean().to_numpy()
    # 추세선 (단기 45봉 상단) — 현재 봉 제외
    hv = df["high"].to_numpy(float)
    su = np.full(len(df), np.nan)
    for t in range(60, len(df)):
        r = fit_line(hv, t, 45, "upper")
        if r:
            su[t] = r[3]
    F["su"] = su
    F["t"] = df["ts_utc"].to_numpy(np.int64)
    et = pd.to_datetime(F["t"], unit="s", utc=True).tz_convert("America/New_York")
    mins = np.asarray(et.hour) * 60 + np.asarray(et.minute)
    F["rth"] = (mins >= 9 * 60 + 30) & (mins < 16 * 60)   # 미국 정규장 (뉴욕 09:30~16:00)
    return F


def entry_sig(F: dict, name: str) -> tuple[np.ndarray, int]:
    c, m5, m20, m40, m60, m200, atr, s20, rsi, m2c = (F[k] for k in ("close", "ma5", "ma20", "ma40", "ma60", "ma200", "atr", "s20", "rsi", "m200chg"))
    sp = np.r_[np.nan, s20[:-1]]
    pc = np.r_[np.nan, c[:-1]]
    ok = np.isfinite(m200) & np.isfinite(s20) & np.isfinite(sp) & np.isfinite(m2c)
    first = lambda x: x & ~np.r_[False, x[:-1]]  # noqa: E731
    slope = ok & (sp <= 0) & (s20 > 0) & (c > m200) & (m2c >= 0) & (rsi >= 50)
    if name == ENTRIES[0]:
        return slope, 1
    if name == ENTRIES[1]:
        return slope & (F["adx"] < 25), 1
    if name == ENTRIES[2]:
        gap = (m40 - m20) / atr
        g1, g2, g3 = (np.r_[np.full(k, np.nan), gap[:-k]] for k in (1, 2, 3))
        return first(ok & (c > m200) & (m20 < m40) & (gap <= 0.25) & (gap < g1) & (g1 < g2) & (g2 < g3) & (s20 > 0)), 1
    if name == ENTRIES[3]:
        return ok & (c > m200) & (np.r_[np.nan, m20[:-1]] <= np.r_[np.nan, m40[:-1]]) & (m20 > m40), 1
    if name == ENTRIES[4]:
        return first(ok & (m5 > m20) & (m20 > m40) & (s20 > 0) & (c > m200) & (m2c >= 0)), 1
    if name == ENTRIES[5]:
        return first(ok & (np.abs(c - m200) <= atr) & (m5 > m40) & (m40 > m20)), 1
    if name == ENTRIES[6]:
        su = F["su"]
        psu = np.r_[np.nan, su[:-1]]
        return ok & np.isfinite(su) & (c > su) & (pc <= psu) & (c > m200) & (m2c >= 0) & (c > m20), 1
    if name == ENTRIES[7]:
        rp = np.r_[np.nan, rsi[:-1]]
        return ok & (c > m200) & (m2c >= 0) & (rp < 30) & (rsi >= 30), 1
    if name == ENTRIES[8]:
        return ok & (np.r_[np.nan, m20[:-1]] >= np.r_[np.nan, m60[:-1]]) & (m20 < m60) & (s20 < 0), -1
    raise ValueError(name)


def simulate(F: dict, spec: dict, sig: np.ndarray, side: int, exit_: str) -> list[dict]:
    o, h, l, c, atr, s20, m20, m50, m200 = (F[k] for k in ("open", "high", "low", "close", "atr", "s20", "ma20", "ma50", "ma200"))
    tick, tv, mtv, comm, mcomm = spec["tick"], spec["tick_value"], spec["micro_tick_value"], spec["comm_std"], spec["comm_micro"]
    n = len(c)
    half = exit_.startswith("반반")
    out = []
    i = 210
    while i < n - 1:
        if not sig[i]:
            i += 1
            continue
        ei, ep = i + 1, o[i + 1]
        risk = max((atr[i] if np.isfinite(atr[i]) else ep * 0.001) * 1.5, tick * 4)
        stop = ep - risk * side
        tgt = ep + 2 * risk * side
        best = ep
        units = ["A", "B"] if half else ["A"]
        res: dict[str, tuple[float, bool, int]] = {}
        pend: list[str] = []
        b20 = b50 = 0
        was = bool(s20[ei] * side > 0)
        j = ei
        while j < n and len(res) < len(units):
            for u in pend:
                res[u] = (o[j], False, j)
            pend = []
            opn = [u for u in units if u not in res]
            if not opn:
                break
            hit_stop = (side == 1 and (o[j] <= stop or l[j] <= stop)) or (side == -1 and (o[j] >= stop or h[j] >= stop))
            if hit_stop:
                px = o[j] if ((side == 1 and o[j] <= stop) or (side == -1 and o[j] >= stop)) and j > ei else stop
                for u in opn:
                    res[u] = (px, True, j)
                break
            if exit_ == "2R 익절" and ((side == 1 and h[j] >= tgt) or (side == -1 and l[j] <= tgt)):
                res["A"] = (tgt, False, j)
                break
            if j + 1 < n:
                if s20[j] * side > 0:
                    was = True
                bend = was and s20[j] * side < 0
                b20 = b20 + 1 if (c[j] - m20[j]) * side < 0 else 0
                b50 = b50 + 1 if (c[j] - m50[j]) * side < 0 else 0
                best = max(best, h[j]) if side == 1 else min(best, l[j])
                for u in opn:
                    if exit_ == "기울기 꺾임" and bend:
                        pend.append(u)
                    elif half and u == "A" and bend:
                        pend.append(u)
                    elif half and u == "B" and (c[j] - m200[j]) * side < 0:
                        pend.append(u)
                    elif exit_ == "20선 3봉 이탈" and b20 >= 3:
                        pend.append(u)
                    elif exit_ == "50선 2봉 이탈" and b50 >= 2:
                        pend.append(u)
                    elif exit_ == "2R 익절" and j - ei >= 240:   # 4시간 안에 안 끝나면 정리
                        pend.append(u)
                if exit_ == "ATR3 추적" and np.isfinite(atr[j]):
                    trail = best - 3 * atr[j] * side
                    stop = max(stop, trail) if side == 1 else min(stop, trail)
            j += 1
        for u in units:
            if u not in res:
                res[u] = (c[n - 1], False, n - 1)
        rs, us = [], []
        for u in units:
            px, sh, _ = res[u]
            ticks = (px - ep) * side / tick - 2 - (1 if sh else 0)
            rs.append((ticks * tv - comm) / (risk / tick * tv))
            us.append(ticks * mtv - mcomm)
        out.append(dict(t=int(F["t"][ei]), r=float(np.mean(rs)), usd=float(np.sum(us)), bars=max(res[u][2] for u in units) - ei))
        i = max(res[u][2] for u in units)
    return out


def summ(tr: list[dict]) -> dict:
    if not tr:
        return dict(n=0, win=np.nan, r=np.nan, usd=0.0, dd=0.0, t=np.nan)
    r = np.array([x["r"] for x in tr]); u = np.array([x["usd"] for x in tr])
    cum = np.cumsum(u)
    se = r.std(ddof=1) / np.sqrt(len(r)) if len(r) > 1 else np.nan
    return dict(n=len(r), win=float(np.mean(u > 0) * 100), r=float(r.mean()), usd=float(u.sum()),
                dd=float(np.max(np.maximum.accumulate(np.r_[0, cum]) - np.r_[0, cum])), t=float(r.mean() / se) if se else np.nan)


def main() -> None:
    pd.set_option("display.width", 260); pd.set_option("display.max_rows", 200)
    store = ROOT / "research_out" / "fstore"
    store.mkdir(parents=True, exist_ok=True)
    data = {}
    for spec in FUTURES:
        raw = fetch_1m(spec["symbol"])
        r60 = yahoo_history(spec["symbol"], "730d", "60m")
        adj, applied = apply_rolls(raw, detect_rolls(spec, r60, store, []))
        F = feats(adj)
        kst = lambda t: datetime.fromtimestamp(t, timezone(timedelta(hours=9))).strftime("%m-%d %H:%M")  # noqa: E731
        print(f"{spec['name']}: 1분봉 {len(adj):,}개 ({kst(adj.ts_utc.iloc[0])} ~ {kst(adj.ts_utc.iloc[-1])}) · 월물 보정 {len(applied)}건", flush=True)
        data[spec["code"]] = dict(spec=spec, F=F)
    t_all = np.concatenate([d["F"]["t"] for d in data.values()])
    split = int(np.median(t_all))
    print("나누는 시점:", datetime.fromtimestamp(split, timezone(timedelta(hours=9))).strftime("%m-%d %H:%M"), "(앞=학습, 뒤=검증)")
    rows = []
    for en, ex, se in itertools.product(ENTRIES, EXITS, SESS):
        rec = dict(매수=en, 매도=ex, 시간=se)
        pa, pb = [], []
        for code, d in data.items():
            sig, side = entry_sig(d["F"], en)
            if se == "미국 정규장":
                sig = sig & d["F"]["rth"]
            tr = simulate(d["F"], d["spec"], sig, side, ex)
            a = [x for x in tr if x["t"] < split]; b = [x for x in tr if x["t"] >= split]
            rec[f"{code}_검증R"] = summ(b)["r"]
            rec[f"{code}_검증$"] = summ(b)["usd"]
            pa += a; pb += b
        sa, sb = summ(pa), summ(pb)
        rec.update({"학습_거래": sa["n"], "학습_승률": sa["win"], "학습_R": sa["r"], "학습_$": sa["usd"],
                    "검증_거래": sb["n"], "검증_승률": sb["win"], "검증_R": sb["r"], "검증_$": sb["usd"], "검증_최대손실": sb["dd"], "검증_t": sb["t"]})
        rows.append(rec)
    R = pd.DataFrame(rows)
    R.to_csv(ROOT / "research_out" / "futures_1m_rules.csv", index=False)
    cols = ["매수", "매도", "시간", "학습_거래", "학습_승률", "학습_R", "검증_거래", "검증_승률", "검증_R", "검증_$", "검증_최대손실", "NQ_검증R", "GC_검증R", "CL_검증R"]
    print("\n== 학습 기간 상위 10 (거래 30회 이상) → 검증 기간 성적 ==")
    print(R[R["학습_거래"] >= 30].sort_values("학습_R", ascending=False).head(10)[cols].round(2).to_string(index=False))
    print("\n== 지금 규칙 (기울기 전환 + 반반) ==")
    print(R[(R.매수 == ENTRIES[0]) & (R.매도 == "반반(기울기+200선)")][cols].round(2).to_string(index=False))
    print("\n== 매수별 평균 / 매도별 평균 / 시간대별 평균 (학습·검증 1회 R, 승률) ==")
    for k in ("매수", "매도", "시간"):
        print(R.groupby(k)[["학습_R", "검증_R", "학습_승률", "검증_승률"]].mean().round(3).sort_values("검증_R", ascending=False).to_string(), "\n")
    print(f"검증 기간에 이익(1회 R>0)인 조합: {(R['검증_R'] > 0).mean() * 100:.0f}% / 전체 {len(R)}개 · 학습-검증 순위 상관 {R[['학습_R', '검증_R']].corr(method='spearman').iloc[0, 1]:+.2f}")


if __name__ == "__main__":
    main()
