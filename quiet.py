"""밤 0~7시(한국)에는 예약 실행이 늦게 돌아도 텔레그램을 보내지 않음. 직접 누른 실행은 그대로 보냄."""

from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone

KST = timezone(timedelta(hours=9))
START, END = 0, 7


def is_night(now: datetime | None = None) -> bool:
    return START <= (now or datetime.now(KST)).astimezone(KST).hour < END


def hold(now: datetime | None = None) -> bool:
    return os.environ.get("GITHUB_EVENT_NAME") == "schedule" and is_night(now)
