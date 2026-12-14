"""선물: 모든 전략에 '추세선 돌파 이후' 조건 — 롱은 상단 추세선 위로 돌파한 뒤, 숏은 하단 추세선 아래로 뚫은 뒤에만 진입.

추세선 = 사이트 차트와 같은 바깥 접선 (engine.fit_line, 현재 봉 제외 → 미래 정보 없음)
  1시간봉: 단기 20봉 · 장기 150봉, '최근' = 48봉(약 2일) 안      일봉: 단기 45일 · 장기 180일, '최근' = 20일 안
조건: 없음 / 단기선 / 장기선 / 둘 중 하나 / 반전만(롱: 내려오던 상단선 돌파, 숏: 올라가던 하단선 이탈)
전략: research_short_grid의 진입 10 × 필터 3(없음·200선·긴선) × 청산 7, 롱(가격 뒤집어 적용)·숏
자료: 1시간봉 2년(월물 보정, 앞 ~2025-11 / 뒤 2025-12~) · 일봉 25년(앞 2001~2012 / 뒤 2013~)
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
from research_short_grid import EXITS, entries, features, filters, sim_short  # noqa: E402

STORE = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "futures_out" / "futures" / "store"
TS = lambda s: int(pd.Timestamp(s, tz="UTC").timestamp())  # noqa: E731
TFS = {
    "1시간봉": dict(brk=(50, 100), long=1000, month=480, time=48, warm=1000, tl=(20, 150), recent=48, split=TS("2025-12-01")),
    "일봉": dict(brk=(20, 55), long=200, month=21, time=10, warm=250, tl=(45, 180), recent=20, split=TS("2013-01-01")),
}
FILTERS_USE = ["없음", "200선↓", "긴선↓"]
TLS = ["없음", "단기선", "장기선", "둘중하나", "반전만"]
CURRENT = {"1시간봉": [("롱", "SLP", "200선↓", "S20", "기울기형 롱"), ("롱", "DC_SET", "없음", "LAD", "사다리 롱"), ("롱", "LOSE120", "없음", "LAD", "120선 회복 롱"),
                     ("숏", "DC", "200선↓", "S20", "금 숏(시험)")],
           "일봉": [("롱", "BRK20", "없음", "S50", "일봉 돌파 롱"), ("숏", "X200", "200선↓", "S50", "크루드 숏(시험)")]}


def tl_masks(dd: pd.DataFrame, tf: dict) -> dict[str, np.ndarray]:
    """숏 쪽 기준(dd = 숏이면 원래 가격, 롱이면 뒤집은 가격): 하단 추세선(저가 접선) 아래로 마감한 일이 최근 N봉 안."""
    low, c = dd["low"].to_numpy(float), dd["close"].to_numpy(float)
    n = len(c)
    out = {}
    brk_by = {}
    for w in tf["tl"]:
        val = np.full(n, np.nan); slope = np.full(n, np.nan)
        for t in range(w + 10, n):
            r = E.fit_line(low, t, w, "lower")
            if r:
                val[t], slope[t] = r[3], r[2]
        brk = np.nan_to_num(c < val).astype(bool)
        brk_by[w] = (brk, brk & (slope > 0))           # 반전 = 올라가던 하단선을 깨는 것
    rec = lambda b: pd.Series(b.astype(float)).rolling(tf["recent"], min_periods=1).max().to_numpy() > 0  # noqa: E731
    s, l_ = tf["tl"]
    out["없음"] = np.ones(n, bool)
    out["단기선"] = rec(brk_by[s][0])
    out["장기선"] = rec(brk_by[l_][0])
    out["둘중하나"] = rec(brk_by[s][0] | brk_by[l_][0])
    out["반전만"] = rec(brk_by[s][1] | brk_by[l_][1])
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
                EN, FI, TL = entries(F, tf), filters(F, tf), tl_masks(dd, tf)
                for (en, s), fn, tn, ex in itertools.product(EN.items(), FILTERS_USE, TLS, EXITS):
                    tr = sim_short(F, s & FI[fn] & TL[tn], ex, spec, tf)
                    r = np.array([x["r"] for x in tr]); u = np.array([x["usd"] for x in tr]); t = np.array([x["t"] for x in tr])
                    b = t >= tf["split"] if len(t) else np.array([], bool)
                    rows.append(dict(봉=tfn, 종목=spec["code"], 방향=side, 진입=en, 필터=fn, 추세선=tn, 청산=ex, 거래=len(r),
                                     승률=(r > 0).mean() * 100 if len(r) else np.nan, R=r.sum(), 달러=u.sum(),
                                     앞거래=int((~b).sum()), 앞R=r[~b].sum() if len(r) else 0.0, 뒤거래=int(b.sum()), 뒤R=r[b].sum() if len(r) else 0.0))
                print(f"{tfn} {spec['code']} {side} 완료", flush=True)
    D = pd.DataFrame(rows)
    D.to_csv(ROOT / "research_out" / "tl_filter_futures.csv", index=False)
    report(D)


def report(D: pd.DataFrame) -> None:
    key = ["봉", "종목", "방향", "진입", "필터", "청산"]
    base = D[D.추세선 == "없음"].set_index(key)[["R", "앞R", "뒤R", "거래", "승률"]]
    x = D[D.추세선 != "없음"].join(base, on=key, rsuffix="_기존")
    x = x[x.거래_기존 >= 5]
    for c in ("R", "앞R", "뒤R"):
        x[c + "차"] = x[c] - x[c + "_기존"]
    x["1회R"] = x.R / x.거래.replace(0, np.nan); x["1회R_기존"] = x.R_기존 / x.거래_기존
    for tfn in TFS:
        g = x[x.봉 == tfn]
        print(f"\n################ {tfn} — 조건 붙이기 전과 비교 (조합 {len(g) // 4}개 × 조건 4) ################")
        s = g.groupby(["방향", "추세선"]).agg(거래_남는비율=("거래", lambda v: 0), 평균R차=("R차", "mean"), 앞R차=("앞R차", "mean"), 뒤R차=("뒤R차", "mean"),
                                         좋아진비율=("R차", lambda v: (v > 0).mean() * 100),
                                         앞뒤모두좋아짐=("R차", lambda v: 0), 승률_전=("승률_기존", "mean"), 승률_후=("승률", "mean"),
                                         한번R_전=("1회R_기존", "mean"), 한번R_후=("1회R", "mean"))
        s["거래_남는비율"] = g.groupby(["방향", "추세선"]).apply(lambda v: v.거래.sum() / v.거래_기존.sum() * 100)
        s["앞뒤모두좋아짐"] = g.groupby(["방향", "추세선"]).apply(lambda v: ((v.앞R차 > 0) & (v.뒤R차 > 0)).mean() * 100)
        print(s.round(2).to_string())
        print("  ▶ 종목별 '둘 중 하나' 조건의 평균 R 변화 (앞 / 뒤)")
        print(g[g.추세선 == "둘중하나"].groupby(["방향", "종목"])[["앞R차", "뒤R차"]].mean().round(2).unstack(0).to_string())
        print("  ▶ 지금 쓰는 전략에 붙이면 (3종목 각각 R: 조건 없음 → 단기 / 장기 / 둘중 / 반전)")
        for side, en, fn, ex, nm in CURRENT[tfn]:
            print(f"   {nm} ({en}/{fn}/{ex})")
            for c in ("NQ", "GC", "CL"):
                y = D[(D.봉 == tfn) & (D.종목 == c) & (D.방향 == side) & (D.진입 == en) & (D.필터 == fn) & (D.청산 == ex)].set_index("추세선")
                print(f"     {c}  " + " · ".join(f"{t} {y.loc[t, 'R']:+.1f}R({int(y.loc[t, '거래'])}회, 앞{y.loc[t, '앞R']:+.1f}/뒤{y.loc[t, '뒤R']:+.1f})" for t in TLS))


if __name__ == "__main__":
    main()
