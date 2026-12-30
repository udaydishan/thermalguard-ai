#!/bin/bash
# Double-click to start ThermalGuard AI. Close this window to stop it.
cd "$(dirname "$0")/thermalguard" || exit 1
PORT="${THERMALGUARD_PORT:-8000}"
if curl -fs "http://127.0.0.1:$PORT/api/health" >/dev/null 2>&1; then
  echo "ThermalGuard AI is already running."; open "http://localhost:$PORT"; exit 0
fi
echo "Starting. The first start after moving the folder can take a few minutes."
if ! .venv/bin/python -c "import fastapi, tensorflow" >/dev/null 2>&1; then
  PY=""
  for v in 3.11 3.12 3.10; do command -v "python$v" >/dev/null && { PY="python$v"; break; }; done
  if [ -z "$PY" ]; then
    echo "Python 3.11 is needed. Install it from python.org, then open this file again."; read -r -p "Press Return to close."; exit 1
  fi
  echo "First start on this folder: installing the Python packages (about 2 GB)."
  "$PY" -m venv --clear .venv && .venv/bin/python -m pip install -r requirements.txt || { read -r -p "The installation failed. Press Return to close."; exit 1; }
fi
( for _ in $(seq 600); do sleep 1; curl -fs "http://127.0.0.1:$PORT/api/health" >/dev/null 2>&1 && { open "http://localhost:$PORT"; break; }; done ) &
exec .venv/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port "$PORT"
