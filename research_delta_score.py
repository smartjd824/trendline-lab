"""15분봉 델타 점수로 롱/숏 방향 정하기 — 검토용 (코인 = 진짜 델타가 있는 자료로 먼저 확인)
1) 대체 델타(1분봉 종가 위치 × 거래량: (2C−H−L)/(H−L)·V)가 진짜 델타와 얼마나 같은지 → 선물(델타 없음)에 쓸 수 있는지
2) 델타 점수 (각 +1/−1): 15분 봉델타 · 1시간 델타 합 · 4시간 CVD 기울기 · 하루 CVD 기울기 · 다이버전스(가격 신고가인데 CVD 못 따라옴 = −1, 반대 = +1)
   점수별 다음 1시간 · 4시간 · 하루 수익 / 오른 비율 (BTC ETH SOL, 2023-01~2026-11)
3) 점수로 방향 고르기: 점수 ≥ +k면 롱, ≤ −k면 숏, 그 외 쉼 (매 15분 갱신) — 비용 한쪽 0.04%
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
from research_short_delta import load  # noqa: E402


def sh(a, k=1):
    return np.r_[np.full(k, np.nan), a[:-k]]


def main():
    pd.set_option("display.width", 240)
    rows_corr, rows, sw = [], [], []
    for sym in ("BTCUSDT", "ETHUSDT", "SOLUSDT"):
        d1 = load(sym)
        rng = (d1.high - d1.low).replace(0, np.nan)
        d1["est"] = (((2 * d1.close - d1.high - d1.low) / rng).fillna(0) * d1.volume)
        d1["true"] = 2 * d1.taker_buy - d1.volume
        g = d1.assign(b=(d1.ts // 900) * 900).groupby("b")
        d = pd.DataFrame({"ts": g.ts.first().index.astype(np.int64), "open": g.open.first().values, "high": g.high.max().values, "low": g.low.min().values,
                          "close": g.close.last().values, "volume": g.volume.sum().values, "true": g["true"].sum().values, "est": g.est.sum().values})
        rows_corr.append(dict(코인=sym[:3], **{"15분 상관": d["true"].corr(d.est),
                                               "1시간 합 상관": d["true"].rolling(4).sum().corr(d.est.rolling(4).sum()),
                                               "방향 일치(15분)": (np.sign(d["true"]) == np.sign(d.est)).mean() * 100}))
        c = d.close.to_numpy(); o = d.open.to_numpy(); v = d.volume.to_numpy()
        yr = pd.to_datetime(d.ts, unit="s").dt.year.to_numpy()
        for kind in ("true", "est"):
            de = d[kind].to_numpy()
            cvd = np.cumsum(de)
            dr = de / np.maximum(v, 1e-12)
            s1 = np.sign(dr)
            s2 = np.sign(pd.Series(de).rolling(4).sum().to_numpy())
            s3 = np.sign(cvd - sh(cvd, 16))
            s4 = np.sign(cvd - sh(cvd, 96))
            hi = pd.Series(c).rolling(96).max().to_numpy(); lo = pd.Series(c).rolling(96).min().to_numpy()
            chi = pd.Series(cvd).rolling(96).max().to_numpy(); clo = pd.Series(cvd).rolling(96).min().to_numpy(); cr = chi - clo
            with np.errstate(invalid="ignore"):
                bear = (c >= 0.995 * hi) & (cvd < chi - 0.3 * cr)
                bull = (c <= 1.005 * lo) & (cvd > clo + 0.3 * cr)
            s5 = np.where(bear, -1, np.where(bull, 1, 0))
            score = np.nan_to_num(s1) + np.nan_to_num(s2) + np.nan_to_num(s3) + np.nan_to_num(s4) + s5
            for k, nm in ((4, "1시간"), (16, "4시간"), (96, "하루")):
                fwd = np.r_[c[k:], [np.nan] * k] / np.r_[o[1:], np.nan] - 1
                rows.append(pd.DataFrame(dict(코인=sym[:3], 델타=("진짜" if kind == "true" else "대체"), 기간=nm, 점수=score, 수익=fwd * 100, 해=yr)).iloc[1000:-100])
            # 3) 점수로 방향 고르기 (매 봉 갱신, 다음 봉 시가~다음 봉 시가)
            r1 = np.r_[o[2:] / o[1:-1] - 1, [np.nan, np.nan]]                    # 신호 뒤 다음 봉 시가 → 그다음 봉 시가
            for kth in (3, 4, 5):
                pos = np.where(score >= kth, 1, np.where(score <= -kth, -1, 0)).astype(float)
                turn = np.abs(np.diff(np.r_[0, pos]))
                net = pos * r1 - turn * 0.0004
                for y in (2023, 2024, 2025, 2026):
                    mk = (yr == y) & np.isfinite(net)
                    sw.append(dict(코인=sym[:3], 델타=("진짜" if kind == "true" else "대체"), 기준=f"|점수|≥{kth}", 해=y,
                                   수익=(np.prod(1 + net[mk]) - 1) * 100, 비용전=(np.prod(1 + np.nan_to_num(pos[mk] * r1[mk])) - 1) * 100,
                                   보유비율=(pos[mk] != 0).mean() * 100, 바꾼횟수=int(turn[mk].sum())))
        print(sym, "끝", flush=True)
    print("▶ 1) 대체 델타(1분봉 종가 위치 × 거래량) vs 진짜 델타 — 15분봉")
    print(pd.DataFrame(rows_corr).round(2).to_string(index=False))
    R = pd.concat(rows)
    print("\n▶ 2) 델타 점수(−5~+5)별 다음 수익 % (3코인 합침) — 진짜 델타")
    t = R[R.델타 == "진짜"].assign(점수구간=lambda x: pd.cut(x.점수, [-6, -3.5, -1.5, 1.5, 3.5, 6], labels=["−4~−5", "−2~−3", "−1~+1", "+2~+3", "+4~+5"]))
    p = t.groupby(["기간", "점수구간"]).수익.agg(["count", "mean", lambda x: (x > 0).mean() * 100]).round(3)
    p.columns = ["봉 수", "평균 %", "오른 비율 %"]
    print(p.to_string())
    print("\n  해마다 (4시간 뒤 평균 %, 점수 +4~+5 vs −4~−5)")
    t4 = t[t.기간 == "4시간"]
    print(t4[t4.점수구간.isin(["+4~+5", "−4~−5"])].pivot_table(index="점수구간", columns="해", values="수익", aggfunc="mean").round(3).to_string())
    print("\n  대체 델타로 같은 표 (4시간 뒤)")
    te = R[(R.델타 == "대체") & (R.기간 == "4시간")].assign(점수구간=lambda x: pd.cut(x.점수, [-6, -3.5, -1.5, 1.5, 3.5, 6], labels=["−4~−5", "−2~−3", "−1~+1", "+2~+3", "+4~+5"]))
    print(te.groupby("점수구간").수익.agg(["count", "mean", lambda x: (x > 0).mean() * 100]).round(3).to_string())
    print("\n▶ 3) 점수로 롱/숏/쉼 (매 15분 갱신, 비용 한쪽 0.04%) — 해마다 수익 %")
    W = pd.DataFrame(sw)
    print(W.pivot_table(index=["델타", "기준", "코인"], columns="해", values="수익").round(1).to_string())
    print("\n  (비용 전)")
    print(W.pivot_table(index=["델타", "기준", "코인"], columns="해", values="비용전").round(1).to_string())
    print("\n  보유 비율 % · 1년 바꾼 횟수")
    print(W.groupby(["델타", "기준"])[["보유비율", "바꾼횟수"]].mean().round(0).to_string())


if __name__ == "__main__":
    main()
