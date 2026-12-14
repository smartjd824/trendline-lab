"""주식·코인·선물: 손해 난 거래의 특징을 시장마다 찾고, 서로 비슷한지 비교하고, 가장 긴 자료로 '피하기' 규칙의 효과를 시험.

자료(가능한 최대)
  한국주식(코스피+코스닥)·미국주식·코인: 2020-03~2026-12 순환 포트폴리오 후보 규칙 5개의 실제 매수→매도 기록
      기간: P1 2020-03~2021 · P2 2022~2023(약세장 포함) · P3 2024~
  선물 일봉 25년: 기울기형·사다리·120선 회복·일봉 돌파·200선 돌파·눌림 반등 (롱) — 기간: 2001~09 · 2010~19 · 2020~
  선물 1시간봉 2년: 지금 엔진의 기울기·사다리·120선 회복 — 기간: 앞 ~2025-11 · 뒤 2025-12~ (두 기간뿐)
특징 (신호 봉 기준, 그 봉까지 자료만)
  과열 d20 · d200 (이격, ATR 단위) · RSI · z20/z60 (20·60봉 수익률 ÷ 변동성) · 위치252 (1년 범위 안 위치)
  추세 s20 (20선 5봉 기울기 %) · s200 (200선 10봉 변화 %) · 효율20
  변동성 ATR비 (ATR ÷ 100봉 평균) · 거래량비 (거래량 ÷ 20봉 평균) · 진입갭 (매수 날 시가 갭 ÷ 일간 변동성) · 연속상승 (연속 양봉 수)
  시장 시장z20 (지수 20일 수익률 ÷ 변동성, 주식·코인만) · 요일 · 직전손해 (같은 규칙·종목 직전 거래)
성과 단위 R = 수익률 ÷ (신호 날 1.5 ATR%) → 시장끼리 비교 가능
판정: 특징 5분위(시장마다 전체 자료로 경계) 중 '모든 기간에서 평균 R < 0 이고 그 시장 평균보다 낮은' 구간 = 피할 때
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

NUM = ["d20", "d200", "RSI", "z20", "z60", "위치252", "s20", "s200", "효율20", "ATR비", "거래량비", "진입갭", "연속상승", "시장z20"]
CAT = ["요일", "직전손해"]


def feat_frame(o, h, l, c, v) -> dict[str, pd.DataFrame]:
    """o,h,l,c,v: DataFrame (T×N) — 같은 계산을 모든 시장에."""
    pc = c.shift(1)
    tr = np.fmax(np.fmax(h - l, (h - pc).abs()), (l - pc).abs())
    atr = tr.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    ma20, ma200 = c.rolling(20, min_periods=20).mean(), c.rolling(200, min_periods=200).mean()
    d = c.diff()
    g = d.clip(lower=0).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    ls = (-d).clip(lower=0).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    vol = c.pct_change().rolling(60, min_periods=20).std()
    up = (c > pc).astype(float)
    streak = up.apply(lambda s: s.groupby((s != s.shift()).cumsum()).cumsum()) * up   # 연속 양봉 수
    F = {
        "d20": (c - ma20) / atr, "d200": (c - ma200) / atr, "RSI": 100 - 100 / (1 + g / ls.replace(0, np.nan)),
        "z20": (c / c.shift(20) - 1) / (vol * np.sqrt(20)), "z60": (c / c.shift(60) - 1) / (vol * np.sqrt(60)),
        "위치252": (c - l.rolling(252, min_periods=120).min()) / (h.rolling(252, min_periods=120).max() - l.rolling(252, min_periods=120).min()),
        "s20": (ma20 / ma20.shift(5) - 1) * 100, "s200": (ma200 / ma200.shift(10) - 1) * 100,
        "효율20": (c - c.shift(20)).abs() / d.abs().rolling(20).sum(),
        "ATR비": atr / atr.rolling(100, min_periods=50).mean(),
        "거래량비": v / v.rolling(20, min_periods=10).mean() if v is not None else c * np.nan,
        "진입갭": (o.shift(-1) / c - 1) / vol,          # 신호 다음 날(매수 날) 시가 갭
        "연속상승": streak, "atrpct": atr / c,
    }
    return F


def stock_trades() -> pd.DataFrame:
    from config import ROTATION_CANDIDATES, ROTATION_RULES
    from strategy_lab import Cfg, Lab, REGIME_INDEX, build_indicator_map, simulate
    from backend.rotation import COST
    ind_map = build_indicator_map()
    lab = Lab(ind_map)
    rows = []
    for m, spec in ROTATION_RULES.items():
        p = lab.panel(m, "2020-03-01", "2026-12-31")
        cal, syms = p["cal"], p["syms"]

        def panel_of(col):
            return pd.DataFrame({s: pd.Series(ind_map[s][col].to_numpy(float), index=ind_map[s]["date"].astype(str).to_numpy()).reindex(cal).to_numpy() for s in syms})
        o, h, l, c, v = (panel_of(k) for k in ("open", "high", "low", "close", "volume"))
        Fd = feat_frame(o, h, l, c, v)
        ix = ind_map[REGIME_INDEX[m]]
        ic = pd.Series(ix["close"].to_numpy(float), index=ix["date"].astype(str).to_numpy())
        iz = ((ic / ic.shift(20) - 1) / (ic.pct_change().rolling(60, min_periods=20).std() * np.sqrt(20))).reindex(cal).ffill().to_numpy()
        wd = pd.to_datetime(pd.Series(cal)).dt.weekday.map(dict(enumerate("월화수목금토일"))).to_numpy()
        group = "한국주식" if m in ("KOSPI", "KOSDAQ") else ("미국주식" if m == "US" else "코인")
        done = set()
        for cid, cnd in ROTATION_CANDIDATES.items():
            if cnd.get("mix") or cnd["rules"][m] in done:
                continue
            done.add(cnd["rules"][m])
            sim = simulate(p, Cfg.parse(cnd["rules"][m]), spec["slots"], COST[m], return_state=True, liquidate_end=True)
            opened, last_r = {}, {}
            for t, j, side, px in sim["state"]["log"]:
                if side == "BUY":
                    opened[j] = (t, px)
                elif j in opened:
                    t0, p0 = opened.pop(j)
                    s = t0 - 1
                    if s < 0:
                        continue
                    ret = px / p0 * (1 - COST[m]) ** 2 - 1
                    risk = 1.5 * Fd["atrpct"].iat[s, j]
                    if not np.isfinite(risk) or risk <= 0:
                        continue
                    rec = dict(그룹=group, 시장=m, 규칙=cnd["label"], 종목=syms[j], 날짜=str(cal[s]), 수익률=ret * 100, R=ret / risk,
                               **{k: Fd[k].iat[s, j] for k in NUM if k in Fd}, 시장z20=iz[s], 요일=wd[s])
                    prev = last_r.get(j)
                    rec["직전손해"] = "첫 거래" if prev is None else ("손해 뒤" if prev <= 0 else "이익 뒤")
                    last_r[j] = ret
                    rows.append(rec)
        print(m, "거래", sum(1 for r in rows if r["시장"] == m), flush=True)
    T = pd.DataFrame(rows)
    d = pd.to_datetime(T["날짜"])
    T["기간"] = np.select([d < "2022-01-01", d < "2024-01-01"], ["P1 2020~21", "P2 2022~23"], "P3 2024~")
    return T


def futures_trades() -> pd.DataFrame:
    import futures_engine.engine as E
    from research_futures_short import mirror
    from research_short_grid import entries, features, filters, sim_short
    TF = dict(brk=(20, 55), long=200, month=21, time=10, warm=250)
    STRATS = [("SLP", "200선↓", "S20", "기울기형"), ("DC_SET", "없음", "LAD", "사다리"), ("LOSE120", "없음", "LAD", "120선 회복"),
              ("BRK20", "없음", "S50", "일봉 돌파"), ("X200", "200선↓", "S50", "200선 돌파"), ("PB20", "없음", "TIME", "눌림 반등")]
    rows = []
    for spec in E.FUTURES:
        df = E.yahoo_history(spec["symbol"], "max", "1d").iloc[:-1].reset_index(drop=True)
        one = lambda k: pd.DataFrame({0: df[k].to_numpy(float)})  # noqa: E731
        Fd = feat_frame(one("open"), one("high"), one("low"), one("close"), one("volume"))
        Fm = features(mirror(df).reset_index(drop=True), TF)
        EN, FI = entries(Fm, TF), filters(Fm, TF)
        wd = pd.to_datetime(df["ts_utc"], unit="s").dt.weekday.map(dict(enumerate("월화수목금토일"))).to_numpy()
        for en, fn, ex, nm in STRATS:
            prev = None
            for t in sim_short(Fm, EN[en] & FI[fn], ex, spec, TF):
                s = int(np.searchsorted(Fm["t"], t["t"])) - 1
                rec = dict(그룹="선물(일봉 25년)", 시장=spec["code"], 규칙=nm, 종목=spec["code"], 날짜=str(pd.to_datetime(t["t"], unit="s").date()),
                           수익률=np.nan, R=t["r"], **{k: Fd[k].iat[s, 0] for k in NUM if k in Fd}, 시장z20=np.nan, 요일=wd[s])
                rec["직전손해"] = "첫 거래" if prev is None else ("손해 뒤" if prev <= 0 else "이익 뒤")
                prev = t["r"]
                rows.append(rec)
        print("선물 일봉", spec["code"], flush=True)
    T = pd.DataFrame(rows)
    d = pd.to_datetime(T["날짜"])
    T["기간"] = np.select([d < "2010-01-01", d < "2020-01-01"], ["P1 2001~09", "P2 2010~19"], "P3 2020~")
    return T


def futures_1h_trades(store: Path) -> pd.DataFrame:
    import futures_engine.engine as E
    rows = []
    for spec in E.FUTURES:
        raw = pd.read_csv(store / "continuous" / f"{spec['symbol'].replace('=', '_')}_60m.csv")
        adj, _ = E.apply_rolls(raw, E.detect_rolls(spec, raw, store, []))
        df = E.indicators(adj, 3600)
        d = df[df["complete"]].reset_index(drop=True)
        one = lambda k: pd.DataFrame({0: d[k].to_numpy(float)})  # noqa: E731
        Fd = feat_frame(one("open"), one("high"), one("low"), one("close"), one("volume"))
        ts = d["ts_utc"].to_numpy()
        wd = pd.to_datetime(d["ts_utc"] + 9 * 3600, unit="s").dt.weekday.map(dict(enumerate("월화수목금토일"))).to_numpy()
        for nm, tr in (("기울기", E.run_rules(df, spec)["trades"]), ("사다리", E.run_ladder(df, spec, "gc")["trades"]),
                       ("120회복", E.run_ladder(df, spec, "reclaim")["trades"])):
            prev = None
            for t in sorted(tr, key=lambda x: x["entry_ts"]):
                s = int(np.searchsorted(ts, t["entry_ts"])) - 1
                if s < 0:
                    continue
                rec = dict(그룹="선물(1시간봉 2년)", 시장=spec["code"], 규칙=nm, 종목=spec["code"], 날짜=str(pd.to_datetime(t["entry_ts"], unit="s").date()),
                           수익률=np.nan, R=t["r"], **{k: Fd[k].iat[s, 0] for k in NUM if k in Fd}, 시장z20=np.nan, 요일=wd[s])
                rec["직전손해"] = "첫 거래" if prev is None else ("손해 뒤" if prev <= 0 else "이익 뒤")
                prev = t["r"]
                rows.append(rec)
        print("선물 1시간봉", spec["code"], flush=True)
    T = pd.DataFrame(rows)
    T["기간"] = np.where(pd.to_datetime(T["날짜"]) < "2025-12-01", "P1 앞", "P2 뒤")
    return T


def analyze(T: pd.DataFrame) -> pd.DataFrame:
    """특징·구간별로 기간마다 평균 R → '모든 기간 평균 R<0 이고 그룹 평균보다 낮음' 표시."""
    out = []
    for grp, G in T.groupby("그룹", sort=False):
        per_mean = G.groupby("기간").R.mean()
        for col in NUM + CAT:
            if G[col].notna().sum() < 50:
                continue
            if col in CAT:
                b = G[col].astype(str)
                labels = sorted(b.unique())
            else:
                q = G[col].quantile([.2, .4, .6, .8]).to_numpy()
                edges = np.r_[-np.inf, np.unique(q), np.inf]
                b = pd.cut(G[col], edges, labels=[f"{i + 1}" for i in range(len(edges) - 1)]).astype(str)
                labels = [f"{i + 1}" for i in range(len(edges) - 1)]
                rng = {f"{i + 1}": f"{edges[i]:.2f}~{edges[i + 1]:.2f}" for i in range(len(edges) - 1)}
            for lab in labels:
                m = b == lab
                if m.sum() < 30:
                    continue
                pm = G[m].groupby("기간").R.agg(["mean", "size"])
                if len(pm) < G["기간"].nunique():
                    continue
                bad = all((pm.loc[k, "mean"] < 0) and (pm.loc[k, "mean"] < per_mean[k]) for k in pm.index) and pm["size"].min() >= 10
                out.append(dict(그룹=grp, 특징=col, 구간=lab if col in CAT else f"{lab} ({rng[lab]})", 분위=lab, 거래=int(m.sum()), 비율=m.mean() * 100,
                                평균R=G[m].R.mean(), **{f"{k}": pm.loc[k, "mean"] for k in pm.index}, 모든기간나쁨=bad,
                                빼면개선R=-G[m].R.sum(), 빼면개선_기간들=" / ".join(f"{-G[m & (G.기간 == k)].R.sum():+.1f}" for k in sorted(pm.index))))
    return pd.DataFrame(out)


def main() -> None:
    pd.set_option("display.width", 280); pd.set_option("display.max_rows", 500); pd.set_option("display.max_colwidth", 40)
    store = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "futures_out" / "futures" / "store"
    T = pd.concat([stock_trades(), futures_trades(), futures_1h_trades(store)], ignore_index=True)
    T.to_csv(ROOT / "research_out" / "loss_all_trades.csv", index=False)
    print("\n===== 그룹별 거래 · 승률 · 평균 R (기간별) =====")
    print(T.groupby(["그룹", "기간"]).agg(거래=("R", "size"), 승률=("R", lambda x: (x > 0).mean() * 100), 평균R=("R", "mean")).round(2).to_string())
    print("\n===== 손해 거래 vs 이익 거래 특징 중앙값 (그룹별) =====")
    T["결과"] = np.where(T.R > 0, "이익", "손해")
    print(T.groupby(["그룹", "결과"])[NUM].median().round(2).T.to_string())
    A = analyze(T)
    A.to_csv(ROOT / "research_out" / "loss_all_buckets.csv", index=False)
    print("\n===== 모든 기간에서 나쁜 구간 (피할 때 후보) — 그룹별 =====")
    bad = A[A.모든기간나쁨].sort_values(["그룹", "평균R"])
    print(bad[["그룹", "특징", "구간", "거래", "비율", "평균R", "빼면개선R", "빼면개선_기간들"]].round(2).to_string(index=False))
    print("\n===== 시장끼리 비슷한지: 특징·분위별로 '모든 기간 나쁨'이 나온 그룹 =====")
    sim = bad.groupby(["특징", "분위"])["그룹"].apply(lambda x: ", ".join(x)).reset_index()
    sim["그룹 수"] = sim["그룹"].str.count(",") + 1
    print(sim.sort_values("그룹 수", ascending=False).to_string(index=False))
    print("\n===== 특징별 '가장 나쁜 분위'가 그룹마다 어디인지 (방향 비교) =====")
    w = A[A.특징.isin(NUM)].loc[A[A.특징.isin(NUM)].groupby(["그룹", "특징"]).평균R.idxmin()]
    print(w.pivot(index="특징", columns="그룹", values="분위").to_string())


if __name__ == "__main__":
    main()
