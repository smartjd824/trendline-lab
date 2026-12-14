"""모든 선물 전략을 5분봉으로 — 같은 기간 15분봉·1시간봉과 나란히 비교 (롱·숏 모두).

자료: 선물 자동 실행이 쌓아 둔 5분봉 (futures-data 브랜치, 2026-09-18~, 약 88일) + 월물 교체 보정
      15분봉 = 5분봉 3개씩 묶음, 1시간봉 = 저장된 1시간봉(2년) 중 같은 기간에 진입한 거래만
기간: 앞 절반(학습) / 뒤 절반(시험)
전략: research_short_grid의 진입 10 × 필터 4 × 청산 7을 롱(가격을 뒤집어 적용)·숏 양쪽으로
  롱 진입 이름 = 숏 규칙의 거울:  DC→골든크로스 20↗40 · DC_SET→사다리 매수 · X200→200선 상향 돌파 · LOSE120→120선 회복
                                  BRK→최근 고가 돌파 · PB20→상승 정배열 눌림 반등 · RSI60→RSI 40 위로 · SLP→지금 기울기 매수 · BLOW→급락 반등
  필터(롱): 없음 / 200선 위·상승 / 긴선(1000봉) 위·상승 / 크게(긴선 위 + 한 달 +5%)
  + 정규장만(미국 09:30~16:00 진입) 변형
  청산: S20 · S50 · LAD(30-100-250) · LADF(10-30-60) · T2R(목표 2R) · CH3(3ATR 따라가는 손절) · TIME(48봉)
비용: 미끄러짐 진입·청산 1틱씩(+손절 1틱) + 마이크로 수수료 — 5분봉은 거래가 많아 비용 영향이 큼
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
TF = {
    "5분봉": dict(brk=(50, 100), long=1000, month=1000, time=48, warm=1000),
    "15분봉": dict(brk=(50, 100), long=1000, month=1000, time=48, warm=1000),
    "1시간봉": dict(brk=(50, 100), long=1000, month=480, time=48, warm=1000),
}


def resample(df: pd.DataFrame, sec: int) -> pd.DataFrame:
    g = df.assign(k=(df["ts_utc"] // sec) * sec).groupby("k")
    return pd.DataFrame({"ts_utc": g["ts_utc"].first().index.astype(np.int64), "open": g["open"].first().to_numpy(),
                         "high": g["high"].max().to_numpy(), "low": g["low"].min().to_numpy(), "close": g["close"].last().to_numpy()})


def regular_hours(ts: np.ndarray) -> np.ndarray:
    et = pd.to_datetime(ts, unit="s", utc=True).tz_convert("America/New_York")
    mins = et.hour * 60 + et.minute
    return np.asarray((mins >= 570) & (mins < 960) & (et.weekday < 5))


def main() -> None:
    pd.set_option("display.width", 260); pd.set_option("display.max_rows", 300)
    rows = []
    for spec in E.FUTURES:
        safe = spec["symbol"].replace("=", "_")
        raw60 = pd.read_csv(STORE / "continuous" / f"{safe}_60m.csv")
        raw5 = pd.read_csv(STORE / "continuous" / f"{safe}_5m.csv.gz")
        rolls = E.detect_rolls(spec, raw60, STORE, [])
        a5, _ = E.apply_rolls(raw5[["ts_utc", "open", "high", "low", "close"]], rolls)
        a60, _ = E.apply_rolls(raw60[["ts_utc", "open", "high", "low", "close"]], rolls)
        t0, t1 = int(a5["ts_utc"].iloc[0]), int(a5["ts_utc"].iloc[-1])
        data = {"5분봉": a5, "15분봉": resample(a5, 900), "1시간봉": a60}
        start = t0 + 1000 * 300 + 86400            # 5분봉 준비(1000봉) 뒤부터 모든 봉 공통 기간
        split = start + (t1 - start) // 2
        print(f"{spec['code']} 공통 기간 {pd.to_datetime(start, unit='s'):%m-%d} ~ {pd.to_datetime(t1, unit='s'):%m-%d} · 나눔 {pd.to_datetime(split, unit='s'):%m-%d} · "
              f"5분봉 {len(a5)} · 롤 {len(rolls)}건", flush=True)
        for tfn, df in data.items():
            tf = TF[tfn]
            for side, dd in (("롱", mirror(df)), ("숏", df)):
                F = features(dd.reset_index(drop=True), tf)
                EN, FI = entries(F, tf), filters(F, tf)
                rth = regular_hours(F["t"])
                for (en, s), (fn, f), sess, ex in itertools.product(EN.items(), FI.items(), ("전체", "정규장"), EXITS):
                    sig = s & f & (rth if sess == "정규장" else True)
                    tr = [x for x in sim_short(F, sig, ex, spec, tf) if x["t"] >= start]
                    r = np.array([x["r"] for x in tr]); u = np.array([x["usd"] for x in tr]); t = np.array([x["t"] for x in tr])
                    b = t >= split if len(t) else np.array([], bool)
                    cum = np.cumsum(u) if len(u) else np.zeros(1)
                    rows.append(dict(봉=tfn, 종목=spec["code"], 방향=side, 진입=en, 필터=fn, 시간=sess, 청산=ex, 거래=len(r),
                                     승률=(u > 0).mean() * 100 if len(u) else np.nan, 평균R=r.mean() if len(r) else np.nan,
                                     달러=u.sum(), 최대손실=float(np.max(np.maximum.accumulate(np.r_[0, cum]) - np.r_[0, cum])),
                                     앞거래=int((~b).sum()), 앞달러=u[~b].sum(), 뒤거래=int(b.sum()), 뒤달러=u[b].sum()))
            print(f"   {tfn} 완료", flush=True)
    D = pd.DataFrame(rows)
    D.to_csv(ROOT / "research_out" / "futures_5m_all.csv", index=False)
    report(D)


def report(D: pd.DataFrame) -> None:
    print("\n===== 봉 길이별 전체 그림 (모든 조합) =====")
    g = D.groupby(["봉", "방향"]).agg(조합=("달러", "size"), 평균거래=("거래", "mean"), 플러스비율=("달러", lambda x: (x > 0).mean() * 100),
                                   앞뒤모두플러스=("달러", lambda x: 0), 평균달러=("달러", "mean"), 평균승률=("승률", "mean"))
    both = D.assign(ok=(D.앞달러 > 0) & (D.뒤달러 > 0) & (D.앞거래 >= 5) & (D.뒤거래 >= 5)).groupby(["봉", "방향"])["ok"].mean() * 100
    g["앞뒤모두플러스"] = both
    print(g.round(1).to_string())

    print("\n===== 지금 쓰는 전략을 봉 길이만 바꿔서 (롱, 필터 200선 위·상승) =====")
    cur = [("SLP", "S20", "기울기형(20선 기울기 상승 전환)"), ("DC_SET", "LAD", "사다리(준비+골든크로스, 30-100-250)"), ("LOSE120", "LAD", "120선 회복")]
    for en, ex, nm in cur:
        x = D[(D.방향 == "롱") & (D.진입 == en) & (D.필터 == "200선↓") & (D.청산 == ex) & (D.시간 == "전체")]
        p = x.pivot_table(index="종목", columns="봉", values="달러", aggfunc="sum").round(0)
        n = x.pivot_table(index="종목", columns="봉", values="거래", aggfunc="sum")
        print(f"  ▶ {nm}: 달러 (거래 수)")
        for c in p.index:
            print("     " + c + "  " + " · ".join(f"{tf} {p.loc[c, tf]:+,.0f} ({int(n.loc[c, tf])}회)" for tf in ("5분봉", "15분봉", "1시간봉") if tf in p.columns))

    agg = D.groupby(["봉", "방향", "진입", "필터", "시간", "청산"]).agg(거래=("거래", "sum"), 달러=("달러", "sum"), 앞=("앞달러", "sum"), 뒤=("뒤달러", "sum"),
                                                              앞거래=("앞거래", "sum"), 뒤거래=("뒤거래", "sum"),
                                                              플러스종목=("달러", lambda x: int((x > 0).sum())), 최대손실=("최대손실", "sum")).reset_index()
    for tfn in ("5분봉", "15분봉", "1시간봉"):
        a = agg[agg.봉 == tfn]
        sub = a[a.앞거래 >= 15]
        rho = sub[["앞", "뒤"]].corr(method="spearman").iloc[0, 1]
        print(f"\n################ {tfn} — 3종목 합 · 앞(학습) 순위와 뒤(시험) 순위 상관 {rho:+.2f} ################")
        print("  ▶ 앞(학습) 3종목 합 상위 10 → 뒤(시험)")
        print(sub.sort_values("앞", ascending=False).head(10)[["방향", "진입", "필터", "시간", "청산", "앞거래", "앞", "뒤거래", "뒤", "플러스종목", "최대손실"]].round(0).to_string(index=False))
        ok = a[(a.앞 > 0) & (a.뒤 > 0) & (a.플러스종목 == 3) & (a.앞거래 >= 15) & (a.뒤거래 >= 15)]
        print(f"  ▶ 앞·뒤 모두 플러스 + 3종목 모두 플러스: {len(ok)}개 / {len(a)}")
        print(ok.sort_values("달러", ascending=False).head(10)[["방향", "진입", "필터", "시간", "청산", "거래", "달러", "앞", "뒤", "최대손실"]].round(0).to_string(index=False))
        for key in ("진입", "청산", "필터", "시간"):
            s = a.groupby(["방향", key])["달러"].mean().unstack(0).round(0)
            print(f"  ▶ {key}별 평균 달러 (3종목 합)\n" + s.to_string())


if __name__ == "__main__":
    main()
