"""비트코인 · 솔라나 — 5>60>40 → 5>40>60 신호 매매 규칙 (3단계) · 업비트 + 바이낸스 1시간봉
매수: 신호 + (없음 · 노란 선 24봉 안 돌파 · 거래량 1.5배 · 노란 선+거래량 · 200선 위+MACD 시그널 위 · RSI14<60 · 노란 선+200선 위)
매도: 사다리 10→30→60·손4 · 40선 아래 마감·손3 · +2ATR 1/3+본전·나머지 사다리·손3 · 장세 바꾸기(BTC 일봉 50선 위면 사다리, 아래면 1/3)
비교: 지금 코인 규칙(노란 선+200선+MACD·장세 바꾸기) · 그냥 보유 · 비용 한쪽 0.1% · 최대 10일
"""
from __future__ import annotations

import itertools
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import futures_engine.engine as E  # noqa: E402
from research_coin_combo_1h import comp, mdd  # noqa: E402
import research_coin_partial as P  # noqa: E402
from research_ma_cross import FILES, SPLIT, prep  # noqa: E402

sh = P.sh
LADX, M40X, FOURX = (4.0, None, 0, False), (3.0, None, 0, False), (3.0, 2.0, 1 / 3, True)


def main():
    pd.set_option("display.width", 260); pd.set_option("display.max_rows", 300)
    now = time.time(); cut = now - 365 * 86400
    btc = {"업비트": pd.read_csv(FILES[("업비트", "BTC")]).set_index("ts_utc").close, "바이낸스": pd.read_csv(FILES[("바이낸스", "BTC")]).set_index("ts_utc").close}
    rows, bh = [], {}
    for (ex, coin), f in FILES.items():
        F = prep(f, None if coin == "BTC" else btc[ex])
        o, h, l, c, atr, t, m = F["o"], F["h"], F["l"], F["c"], F["atr"], F["t"], F["m"]
        ev = F["ev"]
        with np.errstate(invalid="ignore"):
            volok = np.nan_to_num(F["volr"]) >= 1.5
            a200 = np.nan_to_num((c > F["ma200"]).astype(float)).astype(bool)
            msig = np.nan_to_num(((F["macd"] > 0) & (F["macd"] > F["sg"])).astype(float)).astype(bool)
            r60 = np.nan_to_num((F["r14"] < 60).astype(float)).astype(bool)
            dv, dt, _, _ = E.major_down_line(h, c, atr)
            pc = sh(c)
            ybrk = np.nan_to_num(((c > dv) & (pc <= sh(dv)) & (dt >= 3)).astype(float)).astype(bool)
        tl = F["tl"]
        ENT = {"신호만": ev, "신호+노란 선": ev & tl, "신호+거래량": ev & volok, "신호+노란 선+거래량": ev & tl & volok,
               "신호+200위+MACD": ev & a200 & msig, "신호+RSI<60": ev & r60, "신호+노란 선+200위": ev & tl & a200,
               "(비교) 지금 코인 규칙": ybrk & a200 & msig}
        up = F["btc50"]
        lad = [m[10], m[30], m[60]]
        for en, es in ENT.items():
            XS = {"사다리·손4": [(es, LADX, lad)], "40선 이탈·손3": [(es, M40X, [m[40]] * 3)], "1/3+본전·손3": [(es, FOURX, lad)],
                  "장세 바꾸기": [(es & up, LADX, lad), (es & ~up, FOURX, lad)]}
            if en.startswith("(비교)"):
                XS = {"장세 바꾸기": XS["장세 바꾸기"]}
            for xn, parts in XS.items():
                for s_, X, ld in parts:
                    for ei, pct in P.sim(o, h, l, c, atr, ld, s_, *X):
                        rows.append((ex, coin, en, xn, int(t[ei]), pct))
        i0, i1 = 1500, np.searchsorted(t, cut)
        bh[(ex, coin)] = dict(전체=(c[-1] / c[i0] - 1) * 100, 낙폭=mdd(np.diff(c[i0:]) / c[i0:-1] * 100) if False else
                              float((c[i0:] / np.maximum.accumulate(c[i0:]) - 1).min() * 100), 최근1년=(c[-1] / c[i1] - 1) * 100)
    D = pd.DataFrame(rows, columns=["거래소", "코인", "매수", "매도", "ts", "pct"])
    D.to_csv(ROOT / "research_out" / "ma_cross_trades.csv", index=False)
    out = []
    for (en, xn), g in D.groupby(["매수", "매도"], sort=False):
        rec = dict(매수=en, 매도=xn)
        for (ex, cn), gg in g.groupby(["거래소", "코인"]):
            gg = gg.sort_values("ts"); k = f"{ex[:1]}{cn}"
            rec[f"{k}_거래"] = len(gg); rec[f"{k}_승률"] = (gg.pct > 0).mean() * 100
            rec[f"{k}_전체"] = comp(gg.pct); rec[f"{k}_앞"] = comp(gg[gg.ts < SPLIT].pct); rec[f"{k}_뒤"] = comp(gg[gg.ts >= SPLIT].pct)
            rec[f"{k}_1년"] = comp(gg[gg.ts >= cut].pct); rec[f"{k}_낙폭"] = mdd(gg.pct)
        out.append(rec)
    R = pd.DataFrame(out)
    for k in ("업BTC", "바BTC", "업SOL", "바SOL"):
        ex, cn = ("업비트" if k[0] == "업" else "바이낸스"), k[1:]
        b = bh[(ex, cn)]
        print(f"\n▶ {ex} {cn} — 그냥 보유: 전체 {b['전체']:+.0f}% · 최대 낙폭 {b['낙폭']:.0f}% · 최근 1년 {b['최근1년']:+.0f}%")
        cols = [f"{k}_{x}" for x in ("거래", "승률", "전체", "앞", "뒤", "1년", "낙폭")]
        print(R[["매수", "매도"] + cols].sort_values(f"{k}_전체", ascending=False).head(12).round(1).to_string(index=False))
    # 4곳 모두 앞·뒤 플러스
    ok = R[[all(R.loc[i, f"{k}_{h}"] > 0 for k in ("업BTC", "바BTC", "업SOL", "바SOL") for h in ("앞", "뒤")) for i in R.index]]
    print(f"\n▶ 4곳(업비트·바이낸스 × BTC·SOL) 모두 앞·뒤 2년 플러스인 규칙: {len(ok)}개")
    if len(ok):
        show = ["매수", "매도"] + [f"{k}_{x}" for k in ("업BTC", "바BTC", "업SOL", "바SOL") for x in ("승률", "전체", "1년", "낙폭")]
        print(ok[show].round(1).to_string(index=False))


if __name__ == "__main__":
    main()
