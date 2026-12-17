"""research_coin_switch 의 '바꾸기(BTC 일봉 50선)' vs 지금 봇 — 코인별 수익률 (4년 · 최근 1년 · 그냥 보유)"""
from __future__ import annotations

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
from research_coin_combo_1h import SETS, comp, mdd  # noqa: E402
from research_coin_improve import daily_flags  # noqa: E402
import research_coin_partial as P  # noqa: E402
from research_coin_switch import LAD, FOUR  # noqa: E402

sh = P.sh


def main():
    pd.set_option("display.width", 250)
    now = time.time(); cut = now - 365 * 86400
    for setname, files in SETS.items():
        btc = pd.read_csv(files["BTC"])
        out = []
        for coin, f in files.items():
            d = pd.read_csv(f)
            o, h, l, c = (d[k].to_numpy(float) for k in ("open", "high", "low", "close"))
            t = d.ts_utc.to_numpy(np.int64)
            pc = sh(c)
            atr = pd.Series(np.fmax(np.fmax(h - l, np.abs(h - pc)), np.abs(l - pc))).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean().to_numpy()
            dv, dt, _, _ = E.major_down_line(h, c, atr)
            cs = pd.Series(c)
            m = {w: cs.rolling(w).mean().to_numpy() for w in (10, 30, 60, 200)}
            macd = (cs.ewm(span=12, adjust=False).mean() - cs.ewm(span=26, adjust=False).mean()).to_numpy()
            sg = pd.Series(macd).ewm(span=9, adjust=False).mean().to_numpy()
            with np.errstate(invalid="ignore"):
                brk = np.nan_to_num(((c > dv) & (pc <= sh(dv)) & (dt >= 3)).astype(float)).astype(bool)
                sig = brk & np.nan_to_num(((c > m[200]) & (macd > 0) & (macd > sg)).astype(float)).astype(bool)
            b = btc.set_index("ts_utc").close.reindex(t).ffill().to_numpy()
            _, up50 = daily_flags(t, b)
            lad = [m[10], m[30], m[60]]
            cur = P.sim(o, h, l, c, atr, lad, brk, *LAD)
            new = sorted(P.sim(o, h, l, c, atr, lad, sig & up50, *LAD) + P.sim(o, h, l, c, atr, lad, sig & ~up50, *FOUR))
            start = t[1500]
            i1 = np.searchsorted(t, cut)
            rec = dict(코인=coin, 그냥보유_전체=(c[-1] / c[1500] - 1) * 100, 그냥보유_1년=(c[-1] / c[i1] - 1) * 100)
            for nm, tr in (("지금", cur), ("새", new)):
                p = np.array([x[1] for x in tr]); ts_ = np.array([t[x[0]] for x in tr])
                y = p[ts_ >= cut]
                rec.update({f"{nm}_거래": len(p), f"{nm}_승률": (p > 0).mean() * 100, f"{nm}_전체": comp(p), f"{nm}_낙폭": mdd(p),
                            f"{nm}_1년거래": len(y), f"{nm}_1년승률": (y > 0).mean() * 100 if len(y) else np.nan, f"{nm}_1년": comp(y)})
            out.append(rec)
        R = pd.DataFrame(out).set_index("코인")
        R.loc["평균"] = R.mean()
        print(f"\n▶ {setname} (시작 {pd.to_datetime(start, unit='s'):%Y-%m-%d}~)")
        print(R.round(1).to_string())


if __name__ == "__main__":
    main()
