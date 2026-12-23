"""코스닥 전체 하루 거래대금(종가×거래량) 받기 — KRX 상장 목록(스팩 제외) × 야후 일봉, 100종목씩 천천히 · 저장해 두고 이어 받기"""
from __future__ import annotations

import io
import sys
import time
from pathlib import Path

import httpx
import pandas as pd
import yfinance as yf

ROOT = Path(__file__).resolve().parent
MKT = {"kosdaq": ("kosdaqMkt", ".KQ", "kosdaq_all"), "kospi": ("stockMkt", ".KS", "kospi_all")}
OUT = ROOT / "research_out" / "kosdaq_all"


def listing(mk: str = "kosdaq") -> pd.DataFrame:
    f = OUT / "list.csv"
    if f.exists():
        return pd.read_csv(f, dtype={"종목코드": str})
    r = httpx.get("https://kind.krx.co.kr/corpgeneral/corpList.do", params={"method": "download", "marketType": MKT[mk][0]}, timeout=60)
    t = pd.read_html(io.StringIO(r.content.decode("euc-kr", errors="ignore")))[0]
    t["종목코드"] = t["종목코드"].astype(str).str.zfill(6)
    t = t[~t["회사명"].str.contains("스팩")]
    t = t[~t["종목코드"].str[-1].isin(list("579K"))]           # 우선주(끝자리 5·7·9·K) 제외
    OUT.mkdir(parents=True, exist_ok=True)
    t.to_csv(f, index=False)
    return t


def main(start="2025-06-01", mk="kosdaq"):
    global OUT
    OUT = ROOT / "research_out" / MKT[mk][2]
    t = listing(mk)
    codes = [c + MKT[mk][1] for c in t["종목코드"]]
    f = OUT / ("daily.csv.gz" if start == "2025-06-01" else f"daily_{start[:4]}.csv.gz")
    have = pd.read_csv(f) if f.exists() else pd.DataFrame(columns=["code", "date", "open", "high", "low", "close", "volume"])
    todo = [c for c in codes if c not in set(have["code"])]
    print(f"전체 {len(codes)} · 이미 {have['code'].nunique()} · 남음 {len(todo)}", flush=True)
    parts = [have]
    for k in range(0, len(todo), 80):
        chunk = todo[k:k + 80]
        for attempt in range(3):
            try:
                D = yf.download(chunk, start=start, interval="1d", group_by="ticker", auto_adjust=False, progress=False, threads=True)
                break
            except Exception as exc:  # noqa: BLE001
                print("재시도", exc); time.sleep(30)
        got = 0
        for c in chunk:
            try:
                d = D[c].dropna(subset=["Close"])
            except Exception:  # noqa: BLE001
                continue
            if len(d) < 20:
                continue
            parts.append(pd.DataFrame({"code": c, "date": d.index.strftime("%Y-%m-%d"), "open": d.Open, "high": d.High, "low": d.Low, "close": d.Close, "volume": d.Volume}))
            got += 1
        print(f"  {k + len(chunk)}/{len(todo)} · 이번 {got}", flush=True)
        pd.concat(parts).to_csv(f, index=False)
        time.sleep(8)


if __name__ == "__main__":
    main(*(sys.argv[1:]))
