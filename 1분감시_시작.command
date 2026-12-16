#!/bin/zsh
# ⚡ 1분 감시기 시작 — 이 창이 열려 있는 동안만 동작 (맥 잠자기 방지 포함). 멈추려면 창을 닫거나 Ctrl+C.
cd "$(dirname "$0")"
echo "⚡ 1분 감시기를 시작합니다. (멈추려면 이 창을 닫거나 Ctrl+C)"
if [ -x .venv/bin/python ]; then PY=.venv/bin/python; else PY=python3; fi
exec caffeinate -i "$PY" monitor_1m.py
