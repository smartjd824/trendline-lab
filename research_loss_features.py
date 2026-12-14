"""마이너스 난 거래의 특징 찾기 → 그때를 피하는 규칙 (선물 1시간봉, 지금 쓰는 기울기·사다리·120선 회복 전략).

거래 기록 = 엔진(run_rules / run_ladder) 그대로 · 1시간봉 2024-07~ (월물 보정) · 앞 ~2025-11 / 뒤 2025-12~
신호 봉(진입 바로 전 봉)의 특징 — 모두 그 봉까지의 자료만 사용:
  과열   d20 (20선 이격, ATR) · d200 (200선 이격, ATR) · RSI · ret20/ret100 (최근 20·100봉 상승률 %) · 위치100 (최근 100봉 범위 안 위치 0~1)
  추세   s20 (20선 기울기) · s200 (200선 10봉 변화 %) · 일봉50/일봉200 (일봉 종가의 50·200일선 대비 %) · 일봉ret20 (일봉 20일 수익률)
  흔들림 효율20/효율100 (|가격 변화| ÷ 움직인 거리 합, 1 = 곧게) · 신호빈도 (최근 200봉 안 같은 전략 진입 수)
  변동성 ATR비 (ATR ÷ 최근 500봉 평균 ATR)
  시간   시간대(한국시간 아시아 08~16 · 유럽 16~22 · 미국 22~06 · 새벽 06~08) · 요일
  직전   직전손해 (같은 전략·종목 바로 앞 거래가 손해) · 연속손해
방법: 앞 기간 거래로 구간 경계(5분위)를 정하고 뒤 기간에 그대로 적용 → 앞·뒤 모두 나쁜 구간만 '피할 때'로 인정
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

STORE = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "futures_out" / "futures" / "store"
SPLIT = int(pd.Timestamp("2025-12-01", tz="UTC").timestamp())
NUM = ["d20", "d200", "RSI", "ret20", "ret100", "위치100", "s20", "s200", "일봉50", "일봉200", "일봉ret20", "효율20", "효율100", "신호빈도", "ATR비"]
CAT = ["시간대", "요일", "직전손해", "연속손해"]


def features(d: pd.DataFrame, daily: pd.DataFrame) -> pd.DataFrame:
    c = d["close"]; atr = d["atr"]
    f = pd.DataFrame(index=d.index)
    f["d20"] = (c - d["ma20"]) / atr
    f["d200"] = (c - d["ma200"]) / atr
    f["RSI"] = d["rsi"]
    f["ret20"] = (c / c.shift(20) - 1) * 100
    f["ret100"] = (c / c.shift(100) - 1) * 100
    lo, hi = d["low"].rolling(100).min(), d["high"].rolling(100).max()
    f["위치100"] = (c - lo) / (hi - lo)
    f["s20"] = d["s20"]
    f["s200"] = d["m200chg"]
    dist = c.diff().abs()
    f["효율20"] = (c - c.shift(20)).abs() / dist.rolling(20).sum()
    f["효율100"] = (c - c.shift(100)).abs() / dist.rolling(100).sum()
    f["ATR비"] = atr / atr.rolling(500, min_periods=100).mean()
    kst = pd.to_datetime(d["ts_utc"] + 9 * 3600, unit="s")
    h = kst.dt.hour
    f["시간대"] = np.select([(h >= 8) & (h < 16), (h >= 16) & (h < 22), (h >= 22) | (h < 6)], ["아시아", "유럽", "미국"], "새벽")
    f["요일"] = kst.dt.weekday.map(dict(enumerate("월화수목금토일")))
    # 일봉 (그 봉 시각 이전에 완성된 일봉만)
    dc = daily["close"]
    dd = pd.DataFrame({"t_done": daily["ts_utc"] + 18 * 3600, "일봉50": (dc / dc.rolling(50).mean() - 1) * 100,
                       "일봉200": (dc / dc.rolling(200).mean() - 1) * 100, "일봉ret20": (dc / dc.shift(20) - 1) * 100})
    idx = np.searchsorted(dd["t_done"].to_numpy(), d["ts_utc"].to_numpy(), side="right") - 1
    for k in ("일봉50", "일봉200", "일봉ret20"):
        v = dd[k].to_numpy()
        f[k] = np.where(idx >= 0, v[np.clip(idx, 0, None)], np.nan)
    return f


def main() -> None:
    pd.set_option("display.width", 260); pd.set_option("display.max_rows", 300)
    rows = []
    for spec in E.FUTURES:
        safe = spec["symbol"].replace("=", "_")
        raw = pd.read_csv(STORE / "continuous" / f"{safe}_60m.csv")
        adj, _ = E.apply_rolls(raw, E.detect_rolls(spec, raw, STORE, []))
        df = E.indicators(adj, 3600)
        d = df[df["complete"]].reset_index(drop=True)
        daily = E.yahoo_history(spec["symbol"], "5y", "1d")
        F = features(d, daily)
        ts = d["ts_utc"].to_numpy()
        strategies = {"기울기": E.run_rules(df, spec)["trades"], "사다리": E.run_ladder(df, spec, "gc")["trades"],
                      "120회복": E.run_ladder(df, spec, "reclaim")["trades"]}
        for sn, trades in strategies.items():
            prev_r, streak, entries = None, 0, []
            for t in sorted(trades, key=lambda x: x["entry_ts"]):
                ei = int(np.searchsorted(ts, t["entry_ts"]))
                si = ei - 1
                if si < 0:
                    continue
                rec = dict(종목=spec["code"], 전략=sn, t=t["entry_ts"], R=t["r"], 달러=t["micro"], 이익=t["r"] > 0, **F.iloc[si].to_dict())
                rec["신호빈도"] = sum(1 for x in entries if si - 200 <= x < si)
                rec["직전손해"] = "없음(첫 거래)" if prev_r is None else ("손해 뒤" if prev_r <= 0 else "이익 뒤")
                rec["연속손해"] = "0" if streak == 0 else ("1" if streak == 1 else "2+")
                rows.append(rec)
                entries.append(si)
                prev_r = t["r"]
                streak = streak + 1 if t["r"] <= 0 else 0
        print(spec["code"], "완료", flush=True)
    T = pd.DataFrame(rows)
    T["기간"] = np.where(T.t >= SPLIT, "뒤", "앞")
    T.to_csv(ROOT / "research_out" / "loss_features_trades.csv", index=False)
    report(T)


def bucket_table(T: pd.DataFrame, col: str) -> pd.DataFrame:
    front = T[T.기간 == "앞"][col].dropna()
    if col in CAT:
        T = T.assign(구간=T[col].astype(str))
    else:
        edges = np.unique(np.quantile(front, [0, .2, .4, .6, .8, 1]))
        edges[0], edges[-1] = -np.inf, np.inf
        labels = [f"{i + 1}" for i in range(len(edges) - 1)]
        T = T.assign(구간=pd.cut(T[col], edges, labels=labels).astype(str))
        rng = {lab: f"{edges[i]:.2f}~{edges[i + 1]:.2f}" for i, lab in enumerate(labels)}
    g = T.groupby(["구간", "기간"]).agg(거래=("R", "size"), 승률=("이익", lambda x: x.mean() * 100), 평균R=("R", "mean"), 합R=("R", "sum")).unstack("기간")
    if col not in CAT:
        g.index = [f"{i} ({rng.get(i, '')})" for i in g.index]
    return g


def report(T: pd.DataFrame) -> None:
    n_f, n_b = (T.기간 == "앞").sum(), (T.기간 == "뒤").sum()
    print(f"\n거래 {len(T)}건 (앞 {n_f} · 뒤 {n_b}) · 승률 {T.이익.mean() * 100:.0f}% · 평균 {T.R.mean():+.2f}R · 합 {T.R.sum():+.1f}R")
    print(T.groupby(["전략", "기간"]).agg(거래=("R", "size"), 승률=("이익", lambda x: x.mean() * 100), 평균R=("R", "mean"), 합R=("R", "sum")).unstack().round(2).to_string())
    print("\n===== 마이너스 거래 vs 플러스 거래: 특징 평균 (앞 · 뒤) =====")
    m = T.groupby(["기간", "이익"])[NUM].median().T.round(2)
    m.columns = [f"{a}·{'이익' if b else '손해'}" for a, b in m.columns]
    print(m.to_string())
    print("\n===== 특징별 구간 성적 (앞 기간으로 경계 · 뒤 기간에 그대로) =====")
    cands = []
    for col in NUM + CAT:
        g = bucket_table(T, col)
        print(f"\n▶ {col}\n" + g.round(2).to_string())
        for idx in g.index:
            try:
                fa, ba = g.loc[idx, ("평균R", "앞")], g.loc[idx, ("평균R", "뒤")]
                fn, bn = g.loc[idx, ("거래", "앞")], g.loc[idx, ("거래", "뒤")]
            except KeyError:
                continue
            if fn >= 15 and bn >= 10 and fa < 0 and ba < 0:
                cands.append((col, idx, fn, fa, bn, ba))
    print("\n===== 앞·뒤 모두 평균 마이너스인 구간 (피할 후보) =====")
    C = pd.DataFrame(cands, columns=["특징", "구간", "앞거래", "앞평균R", "뒤거래", "뒤평균R"]).sort_values("앞평균R")
    print(C.round(2).to_string(index=False))
    rules(T)


def rules(T: pd.DataFrame) -> None:
    """한 가지 특징으로 '이 구간이면 매수 안 함' 규칙: 앞 기간 개선 상위 → 뒤 기간 확인 (전략별 효과도)."""
    out = []
    F = T[T.기간 == "앞"]
    for col in NUM:
        qs = F[col].quantile([.1, .2, .3, .7, .8, .9]).to_dict()
        for q, v in qs.items():
            for side in (("<", ">=") if q <= .3 else (">", "<=")):
                if side in (">=", "<="):
                    continue
                skip = (T[col] < v) if side == "<" else (T[col] > v)
                skip = skip.fillna(False)
                name = f"{col} {side} {v:.2f}"
                fr, bk = T.기간 == "앞", T.기간 == "뒤"
                out.append(dict(규칙=f"{name} 이면 건너뜀", 특징=col, 앞_빠진거래=int((skip & fr).sum()), 앞_빠진R=T.R[skip & fr].sum(),
                                뒤_빠진거래=int((skip & bk).sum()), 뒤_빠진R=T.R[skip & bk].sum(),
                                전략별_뒤=" ".join(f"{s}:{T.R[skip & bk & (T.전략 == s)].sum():+.1f}" for s in T.전략.unique()),
                                종목별_뒤=" ".join(f"{c}:{T.R[skip & bk & (T.종목 == c)].sum():+.1f}" for c in T.종목.unique())))
    for col in CAT:
        for v in T[col].dropna().unique():
            skip = T[col] == v
            fr, bk = T.기간 == "앞", T.기간 == "뒤"
            out.append(dict(규칙=f"{col} = {v} 이면 건너뜀", 특징=col, 앞_빠진거래=int((skip & fr).sum()), 앞_빠진R=T.R[skip & fr].sum(),
                            뒤_빠진거래=int((skip & bk).sum()), 뒤_빠진R=T.R[skip & bk].sum(),
                            전략별_뒤=" ".join(f"{s}:{T.R[skip & bk & (T.전략 == s)].sum():+.1f}" for s in T.전략.unique()),
                            종목별_뒤=" ".join(f"{c}:{T.R[skip & bk & (T.종목 == c)].sum():+.1f}" for c in T.종목.unique())))
    R = pd.DataFrame(out)
    R = R[(R.앞_빠진거래 >= 15)]
    R["앞_개선"] = -R.앞_빠진R
    R["뒤_개선"] = -R.뒤_빠진R
    print("\n===== 건너뛰기 규칙: 앞 기간 개선 상위 15 → 뒤 기간 (개선 = 빠진 거래들의 R 합의 반대, + 면 좋아짐) =====")
    print(R.sort_values("앞_개선", ascending=False).head(15)[["규칙", "앞_빠진거래", "앞_개선", "뒤_빠진거래", "뒤_개선", "전략별_뒤", "종목별_뒤"]].round(1).to_string(index=False))
    ok = R[(R.앞_개선 > 0) & (R.뒤_개선 > 0)].sort_values("뒤_개선", ascending=False)
    print(f"\n===== 앞·뒤 모두 개선되는 규칙: {len(ok)}개 / {len(R)} =====")
    print(ok.head(15)[["규칙", "앞_빠진거래", "앞_개선", "뒤_빠진거래", "뒤_개선", "전략별_뒤", "종목별_뒤"]].round(1).to_string(index=False))
    R.to_csv(ROOT / "research_out" / "loss_features_rules.csv", index=False)


if __name__ == "__main__":
    main()
