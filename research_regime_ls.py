"""큰 흐름(이동평균선)으로 롱·숏 바꾸기 — 언제 롱, 언제 숏이 맞나 (선물 일봉 25년: 나스닥·금·크루드).

큰 흐름 판정 (전날 종가 기준 → 오늘 적용, 미래 정보 없음)
  R1 200선     : 종가 > 200선 → 상승 / 아니면 하락
  R2 50·200    : 50선 > 200선 → 상승 / 아니면 하락
  R3 200선 기울기: 200선 20일 변화 > 0 → 상승 / 아니면 하락
  R4 200선+기울기: 종가 > 200선 & 200선 상승 → 상승 · 종가 < 200선 & 200선 하락 → 하락 · 나머지 쉬기
  R5 배열      : 20>60>120>200 → 상승 · 20<60<120<200 → 하락 · 나머지 쉬기
  R6 50선+기울기 : 종가 > 50선 & 50선 상승 → 상승 · 종가 < 50선 & 50선 하락 → 하락 · 나머지 쉬기
  R7 120일 모멘텀: 120일 수익률 > 0 → 상승 / 아니면 하락
A. 판정별 그 뒤 20일 수익률 (연율) · 오른 비율
B. 따라가기: 상승 → 롱, 하락 → 숏, 쉬기 → 현금 (바뀔 때 비용 0.05%) vs 그냥 보유 vs 상승일 때만 롱
C. 신호 + 흐름: 롱 신호 = 20일 최고가 돌파 → 50일선 이탈 매도 / 숏 신호 = 20일 최저가 이탈 → 50일선 위 되사기 (손절 1.5ATR)
   롱만(흐름 무시) · 흐름 상승일 때 롱 · 흐름 하락일 때 숏 · 둘 다(흐름 따라 롱/숏)
기간: 2001~12 · 2013~19 · 2020~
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
from research_futures_short import mirror  # noqa: E402
from research_short_grid import entries as sg_entries, features as sgf, sim_short  # noqa: E402

ERAS = [("2001~12", "2001-01-01", "2013-01-01"), ("2013~19", "2013-01-01", "2020-01-01"), ("2020~", "2020-01-01", "2100-01-01")]
TFD = dict(brk=(20, 55), long=200, month=21, time=10, warm=250)


def regimes(c: pd.Series) -> dict[str, pd.Series]:
    ma = {w: c.rolling(w).mean() for w in (20, 50, 60, 120, 200)}
    s200 = ma[200] - ma[200].shift(20)
    s50 = ma[50] - ma[50].shift(10)
    up = lambda x: x.astype(float)  # noqa: E731
    R = {
        "R1 200선": np.sign((c > ma[200]).astype(float) - 0.5),
        "R2 50·200": np.sign((ma[50] > ma[200]).astype(float) - 0.5),
        "R3 200선 기울기": np.sign(s200),
        "R4 200선+기울기": up((c > ma[200]) & (s200 > 0)) - up((c < ma[200]) & (s200 < 0)),
        "R5 배열": up((ma[20] > ma[60]) & (ma[60] > ma[120]) & (ma[120] > ma[200])) - up((ma[20] < ma[60]) & (ma[60] < ma[120]) & (ma[120] < ma[200])),
        "R6 50선+기울기": up((c > ma[50]) & (s50 > 0)) - up((c < ma[50]) & (s50 < 0)),
        "R7 120일 모멘텀": np.sign(c / c.shift(120) - 1),
    }
    valid = ma[200].notna() & c.shift(120).notna()
    return {k: v.where(valid).shift(1) for k, v in R.items()}           # 전날 판정 → 오늘


def stats(r: pd.Series) -> tuple[float, float, float]:
    if len(r) < 50:
        return np.nan, np.nan, np.nan
    cagr = ((1 + r).prod() ** (252 / len(r)) - 1) * 100
    sh = r.mean() / r.std() * np.sqrt(252) if r.std() > 0 else 0
    eq = (1 + r).cumprod()
    return cagr, sh, (eq / eq.cummax() - 1).min() * 100


def main() -> None:
    pd.set_option("display.width", 280); pd.set_option("display.max_rows", 300)
    A_rows, B_rows, C_rows = [], [], []
    for spec in E.FUTURES:
        df = E.yahoo_history(spec["symbol"], "max", "1d").iloc[:-1].reset_index(drop=True)
        idx = pd.to_datetime(df["ts_utc"], unit="s").dt.normalize()
        c = pd.Series(df["close"].to_numpy(float), index=idx)
        r1 = c.pct_change().fillna(0)
        fwd20 = c.shift(-20) / c - 1
        R = regimes(c)
        for rn, st in R.items():
            # A. 판정별 그 뒤 20일
            for nm, a, b in ERAS:
                m = (c.index >= a) & (c.index < b) & st.notna()
                for lab, val in (("상승", 1), ("하락", -1), ("쉬기", 0)):
                    mm = m & (st == val)
                    if mm.sum() < 30:
                        continue
                    f = fwd20[mm].dropna()
                    A_rows.append(dict(종목=spec["code"], 판정=rn, 시대=nm, 상태=lab, 날짜비율=mm.sum() / m.sum() * 100,
                                       그뒤20일_연율=((1 + f.mean()) ** (252 / 20) - 1) * 100, 오른비율=(f > 0).mean() * 100))
            # B. 따라가기
            pos = st.fillna(0)
            cost = (pos.diff().abs().fillna(0)) * 0.0005
            strat = {"흐름 따라 롱/숏": pos * r1 - cost, "상승일 때만 롱": pos.clip(lower=0) * r1 - pos.clip(lower=0).diff().abs().fillna(0) * 0.0005,
                     "하락일 때만 숏": pos.clip(upper=0) * r1 - pos.clip(upper=0).diff().abs().fillna(0) * 0.0005}
            for sn, sr in strat.items():
                rec = dict(종목=spec["code"], 판정=rn, 방식=sn)
                for nm, a, b in ERAS:
                    cg, sh, md = stats(sr[(sr.index >= a) & (sr.index < b)])
                    rec[f"{nm}_연"], rec[f"{nm}_샤프"] = cg, sh
                B_rows.append(rec)
        rec = dict(종목=spec["code"], 판정="-", 방식="그냥 보유")
        for nm, a, b in ERAS:
            cg, sh, md = stats(r1[(r1.index >= a) & (r1.index < b)])
            rec[f"{nm}_연"], rec[f"{nm}_샤프"] = cg, sh
        B_rows.append(rec)
        # C. 신호 + 흐름 (R 단위)
        Fl = sgf(mirror(df).reset_index(drop=True), TFD)      # 롱 = 뒤집은 가격의 숏 시뮬레이터
        Fs = sgf(df, TFD)                                      # 숏 = 원래 가격
        L_sig = sg_entries(Fl, TFD)["BRK20"]
        S_sig = sg_entries(Fs, TFD)["BRK20"]
        for rn, st in R.items():
            stv = st.reindex(idx).to_numpy()
            upm, dnm = np.nan_to_num(stv) > 0, np.nan_to_num(stv) < 0
            variants = {"롱만 (흐름 무시)": [(Fl, L_sig)], "흐름 상승일 때 롱": [(Fl, L_sig & upm)], "흐름 하락일 때 숏": [(Fs, S_sig & dnm)],
                        "흐름 따라 롱/숏": [(Fl, L_sig & upm), (Fs, S_sig & dnm)], "숏만 (흐름 무시)": [(Fs, S_sig)]}
            for vn, parts in variants.items():
                trs = []
                for F, sig in parts:
                    trs += sim_short(F, sig, "S50", spec, TFD)
                t = np.array([x["t"] for x in trs]); r = np.array([x["r"] for x in trs])
                rec = dict(종목=spec["code"], 판정=rn, 방식=vn, 거래=len(r), R=r.sum())
                for nm, a, b in ERAS:
                    m = (t >= pd.Timestamp(a).timestamp()) & (t < pd.Timestamp(b).timestamp()) if len(t) else np.array([], bool)
                    rec[nm] = r[m].sum() if len(r) else 0.0
                C_rows.append(rec)
        print(spec["code"], "완료", flush=True)
    A, B, C = pd.DataFrame(A_rows), pd.DataFrame(B_rows), pd.DataFrame(C_rows)
    for nm_, X in (("A", A), ("B", B), ("C", C)):
        X.to_csv(ROOT / "research_out" / f"regime_ls_{nm_}.csv", index=False)
    en = [e[0] for e in ERAS]
    print("\n################ A. 판정별 그 뒤 20일 수익률(연율 %) — 상승 / 하락 / 쉬기 ################")
    pv = A.pivot_table(index=["종목", "판정"], columns=["상태", "시대"], values="그뒤20일_연율").round(0)
    print(pv.to_string())
    print("\n  ▶ '하락' 판정 뒤 20일이 실제로 마이너스(숏이 맞음)였던 시대 수 (3시대 중):")
    dn = A[A.상태 == "하락"].assign(neg=lambda x: x.그뒤20일_연율 < 0).groupby(["판정", "종목"]).neg.sum().unstack()
    print(dn.to_string())
    print("\n################ B. 따라가기 — 연복리 % (샤프) ################")
    for code in ("NQ", "GC", "CL"):
        g = B[B.종목 == code].copy()
        for e in en:
            g[e] = g.apply(lambda r: f"{r[f'{e}_연']:+5.1f}% ({r[f'{e}_샤프']:.2f})", axis=1)
        print(f"▶ {code}\n" + g[["판정", "방식"] + en].to_string(index=False))
    print("\n################ C. 신호 + 흐름 (20일 고가 돌파 롱 / 20일 저가 이탈 숏, 50일선 청산) — R 합 ################")
    s = C.groupby(["판정", "방식"])[["거래", "R"] + en].sum()
    s["3시대 모두+"] = (s[en] > 0).all(axis=1)
    print(s.round(1).to_string())
    print("\n  ▶ 종목별 '흐름 하락일 때 숏' R 합:")
    print(C[C.방식 == "흐름 하락일 때 숏"].pivot_table(index="판정", columns="종목", values="R").round(1).to_string())


if __name__ == "__main__":
    main()
