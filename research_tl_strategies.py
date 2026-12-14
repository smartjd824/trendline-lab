"""추세선을 직접 쓰는 전략들 — 선물 롱·숏 (1시간봉 2년 · 일봉 25년).

추세선 = 사이트 차트와 같은 바깥 접선 (engine.fit_line, 그 봉 제외 → 미래 정보 없음). 창 W: 1시간봉 50·150봉 / 일봉 45·180일
진입 (숏 기준으로 정의, 롱은 가격을 뒤집어 같은 규칙 = 위아래 반대)
  RETEST  하단 지지선을 깨고 내려간 뒤(30봉 안) 그 선까지 반등했다가 다시 아래로 → 숏   (롱: 상단선 돌파 후 되돌림 지지)
  BOUNCE  내려가는 상단 저항선에 닿았다가 전 봉 저가 아래로 마감 → 숏                   (롱: 올라가는 하단선 지지 반등)
  SQZ     상단선↓·하단선↑ 수렴 + 변동성 축소(ATR14 < 0.8 × ATR100) 중 하단선 아래로 마감 → 숏 (롱: 위로 돌파)
  FAKE    상단선을 위로 뚫었다가 3봉 안에 다시 선 아래로 마감 (가짜 돌파) → 숏           (롱: 하단선 가짜 이탈 후 복귀)
  BREAK   하단선 아래로 마감 (단순 이탈) → 숏                                              (롱: 상단선 돌파) — 비교용
청산
  기존: S20(20선) · S50(50선) · LADF(사다리 10-30-60) · T2R(목표 2R) · CH3(3ATR 따라가는 손절) — 손절 1.5ATR(사다리 4ATR)
  TLX   추세선 청산: 숏이면 최근 W봉 상단선 위로 마감하면 되사기 (롱: 올라가는 하단선 아래로 마감하면 매도) · 손절 1.5ATR
비교용 기존 전략: 1시간봉 사다리(DC_SET/LAD) · 일봉 돌파(BRK20/S50)
"""

from __future__ import annotations

import itertools
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import futures_engine.engine as E  # noqa: E402
from research_futures_short import mirror  # noqa: E402
from research_short_grid import entries as base_entries, features, sim_short  # noqa: E402

STORE = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "futures_out" / "futures" / "store"
TS = lambda s: int(pd.Timestamp(s, tz="UTC").timestamp())  # noqa: E731
TFS = {
    "1시간봉": dict(brk=(50, 100), long=1000, month=480, time=48, warm=1000, W=(50, 150), split=TS("2025-12-01")),
    "일봉": dict(brk=(20, 55), long=200, month=21, time=10, warm=250, W=(45, 180), split=TS("2013-01-01")),
}
EXITS = ["S20", "S50", "LADF", "T2R", "CH3", "TLX"]


def lines(dd: pd.DataFrame, w: int) -> dict[str, np.ndarray]:
    hi, lo = dd["high"].to_numpy(float), dd["low"].to_numpy(float)
    n = len(hi)
    out = {k: np.full(n, np.nan) for k in ("up", "up_s", "lo", "lo_s")}
    for t in range(w + 10, n):
        r = E.fit_line(hi, t, w, "upper")
        if r:
            out["up"][t], out["up_s"][t] = r[3], r[2]
        r = E.fit_line(lo, t, w, "lower")
        if r:
            out["lo"][t], out["lo_s"][t] = r[3], r[2]
    return out


def tl_entries(F: dict, L: dict) -> dict[str, np.ndarray]:
    c, h, l = F["close"], F["high"], F["low"]
    atr = F["atr"]
    n = len(c)
    cp, lp = np.r_[np.nan, c[:-1]], np.r_[np.nan, l[:-1]]
    up, lo, up_s, lo_s = L["up"], L["lo"], L["up_s"], L["lo_s"]
    with np.errstate(invalid="ignore"):
        brk_dn = (c < lo) & (cp >= np.r_[np.nan, lo[:-1]])
        out = {"BREAK": brk_dn}
        # RETEST: 이탈 때의 선을 그대로 연장해 두고, 30봉 안에 그 선까지 반등(고가 ≥ 선 − 0.25ATR) 후 선 아래·전 봉보다 낮게 마감
        ret = np.zeros(n, bool)
        last = None   # (이탈 봉, 그 봉의 선 값, 기울기)
        for t in range(1, n):
            if brk_dn[t] and np.isfinite(lo_s[t]):
                last = (t, lo[t], lo_s[t])
                continue
            if last and 2 <= t - last[0] <= 30:
                lv = last[1] + last[2] * (t - last[0])
                if h[t] >= lv - 0.25 * atr[t] and c[t] < lv and c[t] < cp[t]:
                    ret[t] = True
                    last = None
            elif last and t - last[0] > 30:
                last = None
        out["RETEST"] = ret
        out["BOUNCE"] = (up_s < 0) & (h >= up - 0.25 * atr) & (c < up) & (c < lp)
        atr100 = pd.Series(atr).rolling(100, min_periods=50).mean().to_numpy()
        out["SQZ"] = (up_s < 0) & (lo_s > 0) & (atr < 0.8 * atr100) & brk_dn
        above = c > up
        fake = np.zeros(n, bool)
        for k in (1, 2, 3):
            was = np.r_[np.zeros(k, bool), above[:-k]]
            fake |= was & (c < up)
        out["FAKE"] = fake & ~np.r_[False, fake[:-1]]
    return {k: np.nan_to_num(v.astype(float)).astype(bool) for k, v in out.items()}


def sim(F: dict, sig: np.ndarray, ex: str, spec: dict, tf: dict, tlx: np.ndarray) -> list[dict]:
    """숏 기준 시뮬레이션. TLX만 여기서, 나머지는 research_short_grid.sim_short."""
    if ex != "TLX":
        return sim_short(F, sig, ex, spec, tf)
    o, h, c, atr = F["open"], F["high"], F["close"], F["atr"]
    tick, mtv, comm = spec["tick"], spec["micro_tick_value"], spec["comm_micro"]
    n, out, i = len(c), [], tf["warm"]
    while i < n - 1:
        if not sig[i] or not np.isfinite(atr[i]):
            i += 1
            continue
        ei, ep, a = i + 1, o[i + 1], atr[i]
        stop = ep + 1.5 * a
        j, xp, st = ei, None, False
        while j < n:
            if j > ei and o[j] >= stop:
                xp, st = o[j], True; break
            if h[j] >= stop:
                xp, st = stop, True; break
            if j + 1 < n and j > ei and np.isfinite(tlx[j]) and c[j] > tlx[j]:
                xp = o[j + 1]; j += 1; break
            j += 1
        if xp is None:
            xp, j = c[-1], n - 1
        ticks = (ep - xp) / tick - 2 - (1 if st else 0)
        out.append(dict(t=int(F["t"][ei]), r=(ep - xp - (2 + st) * tick) / (1.5 * a), usd=ticks * mtv - comm))
        i = max(j, i + 1)
    return out


def load(tfn: str, spec: dict) -> pd.DataFrame:
    if tfn == "1시간봉":
        raw = pd.read_csv(STORE / "continuous" / f"{spec['symbol'].replace('=', '_')}_60m.csv")
        adj, _ = E.apply_rolls(raw[["ts_utc", "open", "high", "low", "close"]], E.detect_rolls(spec, raw, STORE, []))
        return adj.reset_index(drop=True)
    return E.yahoo_history(spec["symbol"], "max", "1d").iloc[:-1].reset_index(drop=True)


def main() -> None:
    pd.set_option("display.width", 260); pd.set_option("display.max_rows", 300)
    rows = []
    for tfn, tf in TFS.items():
        for spec in E.FUTURES:
            df = load(tfn, spec)
            for side, dd in (("롱", mirror(df).reset_index(drop=True)), ("숏", df)):
                F = features(dd, tf)
                base = base_entries(F, tf)
                ref = {"사다리(기존)": (base["DC_SET"], "LADF"), "돌파(기존)": (base[f"BRK{tf['brk'][0]}"], "S50")}
                for w in tf["W"]:
                    L = lines(dd, w)
                    EN = tl_entries(F, L)
                    for (en, s), ex in itertools.product(EN.items(), EXITS):
                        tr = sim(F, s, ex, spec, tf, L["up"])
                        rows.append(rec(tfn, spec, side, f"{en}{w}", ex, tr, tf))
                for nm, (s, ex) in ref.items():
                    rows.append(rec(tfn, spec, side, nm, ex, sim_short(F, s, ex, spec, tf), tf))
                print(f"{tfn} {spec['code']} {side} 완료", flush=True)
    D = pd.DataFrame(rows)
    D.to_csv(ROOT / "research_out" / "tl_strategies.csv", index=False)
    report(D)


def rec(tfn, spec, side, en, ex, tr, tf):
    r = np.array([x["r"] for x in tr]); u = np.array([x["usd"] for x in tr]); t = np.array([x["t"] for x in tr])
    b = t >= tf["split"] if len(t) else np.array([], bool)
    cum = np.cumsum(r) if len(r) else np.zeros(1)
    return dict(봉=tfn, 종목=spec["code"], 방향=side, 진입=en, 청산=ex, 거래=len(r), 승률=(r > 0).mean() * 100 if len(r) else np.nan,
                평균R=r.mean() if len(r) else np.nan, R=r.sum(), 달러=u.sum(), 최대손실R=float(np.max(np.maximum.accumulate(np.r_[0, cum]) - np.r_[0, cum])),
                앞거래=int((~b).sum()), 앞R=r[~b].sum() if len(r) else 0.0, 뒤거래=int(b.sum()), 뒤R=r[b].sum() if len(r) else 0.0)


def report(D: pd.DataFrame) -> None:
    for tfn in TFS:
        g = D[D.봉 == tfn]
        print(f"\n################ {tfn} ################")
        a = g.groupby(["방향", "진입", "청산"]).agg(거래=("거래", "sum"), R=("R", "sum"), 앞R=("앞R", "sum"), 뒤R=("뒤R", "sum"),
                                                플러스종목=("R", lambda x: int((x > 0).sum())), 최대손실R=("최대손실R", "sum")).reset_index()
        a["평균R"] = a.R / a.거래.replace(0, np.nan)
        for side in ("롱", "숏"):
            x = a[a.방향 == side]
            print(f"  ▶ {side}: 진입별 최고 청산 (3종목 합 R · 앞/뒤 · 플러스 종목 수)")
            best = x.loc[x.groupby("진입")["R"].idxmax()].sort_values("R", ascending=False)
            print(best[["진입", "청산", "거래", "평균R", "R", "앞R", "뒤R", "플러스종목", "최대손실R"]].round(2).to_string(index=False))
            print(f"  ▶ {side}: 진입별 평균 (모든 청산)")
            print(x.groupby("진입")[["R", "앞R", "뒤R"]].mean().round(1).sort_values("R", ascending=False).T.to_string())
            print(f"  ▶ {side}: 청산별 평균 (추세선 진입만)")
            y = x[~x.진입.str.contains("기존")]
            print(y.groupby("청산")[["R", "앞R", "뒤R"]].mean().round(1).sort_values("R", ascending=False).T.to_string())
        ok = a[(a.앞R > 0) & (a.뒤R > 0) & (a.플러스종목 == 3) & ~a.진입.str.contains("기존")]
        print(f"  ▶ 앞·뒤 모두 플러스 + 3종목 모두 플러스: {len(ok)}개 / {len(a[~a.진입.str.contains('기존')])}")
        print(ok.sort_values("R", ascending=False).head(12)[["방향", "진입", "청산", "거래", "평균R", "R", "앞R", "뒤R", "최대손실R"]].round(2).to_string(index=False))
        print("  ▶ 기존 전략 (비교)")
        print(a[a.진입.str.contains("기존")][["방향", "진입", "청산", "거래", "평균R", "R", "앞R", "뒤R", "플러스종목", "최대손실R"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
