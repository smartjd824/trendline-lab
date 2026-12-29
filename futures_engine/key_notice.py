"""🔑 예약 사이트(cron-job.org)에 넣은 GitHub 키가 끝나기 전에 텔레그램으로 알림. 키 자체는 여기에 없음(날짜만).

새 키를 넣은 뒤 텔레그램에 /키교체 (오늘부터 90일) 또는 /키교체 2027-06-25 (끝나는 날) 를 보내면 날짜가 다시 맞춰짐.
"""

from __future__ import annotations

from datetime import date, timedelta

DAYS = 90
FIRST = "2027-03-29"                 # 첫 키: 2026-12-29에 만든 90일짜리
STAGES = (14, 7, 3, 1, 0)            # 며칠 남았을 때 알릴지


def expiry(state: dict) -> date:
    return date.fromisoformat(state.get("key_expiry") or FIRST)


def command(state: dict, cmd: str, today: date) -> str | None:
    """'키교체 [날짜]' 명령이면 답장 문구, 아니면 None."""
    w = cmd.split()
    if not w or w[0] not in ("키교체", "키날짜"):
        return None
    if len(w) > 1:
        try:
            d = date.fromisoformat(w[1].replace(".", "-").replace("/", "-"))
        except ValueError:
            return "❓ 날짜는 이렇게 보내 주세요: /키교체 2027-06-25"
        if d <= today:
            return "❓ 끝나는 날은 오늘보다 뒤여야 합니다. 예) /키교체 2027-06-25"
    elif w[0] == "키날짜":
        d = expiry(state)
        return f"🔑 예약 사이트 키는 <b>{d}</b>에 끝납니다 ({(d - today).days}일 남음)."
    else:
        d = today + timedelta(days=DAYS)
    state["key_expiry"] = d.isoformat()
    state.pop("key_notice", None)
    return f"🔑 키 끝나는 날을 <b>{d}</b>로 맞췄습니다. {STAGES[0]}일 전부터 다시 알려 드립니다."


def notice(state: dict, today: date) -> tuple[str, str] | None:
    """(보낸 표시, 문구). 단계마다 한 번만."""
    d = expiry(state)
    left = (d - today).days
    if left > STAGES[0]:
        return None
    mark = f"{d}:{min(s for s in STAGES if s >= left) if left >= 0 else 'end'}"
    if state.get("key_notice") == mark:
        return None
    head = f"{left}일 남았습니다" if left > 0 else "오늘 끝납니다" if left == 0 else "끝났습니다 — 매시간 실행이 멈췄을 수 있습니다"
    return mark, (f"🔑 <b>예약 사이트 키가 {head}</b> ({d})\n"
                  "1. GitHub → Settings → Developer settings → Fine-grained tokens → '매시간 알림' → <b>Regenerate token</b> (90일)\n"
                  "2. cron-job.org → 작업 Edit → Advanced → Authorization 칸을 <code>Bearer 새키</code>로 바꾸고 저장\n"
                  "3. Test run이 204나 200이면 성공 → 여기에 /키교체 보내기\n"
                  "※ 키는 이 채팅에 붙이지 마세요.")
