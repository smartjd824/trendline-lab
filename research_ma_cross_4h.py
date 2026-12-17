"""research_ma_cross_trade 를 4시간봉으로 (1시간봉 → 4시간봉 묶음) — 같은 신호·조건·매도 · 최대 보유 240봉(40일)"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import research_ma_cross as M  # noqa: E402
M.FILES.clear()
M.FILES.update({(ex, cn): ROOT / "research_out" / "h4" / f"{ex}_{cn}.csv" for ex in ("업비트", "바이낸스") for cn in ("BTC", "SOL")})
import research_ma_cross_trade as T  # noqa: E402
T.FILES = M.FILES
if __name__ == "__main__":
    T.main()
