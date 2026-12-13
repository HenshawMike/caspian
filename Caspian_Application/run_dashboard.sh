#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${ROOT_DIR}/../.venv/bin/python"
if [ -x "${ROOT_DIR}/.venv/bin/python" ]; then
  PYTHON_BIN="${ROOT_DIR}/.venv/bin/python"
fi

echo "Starting Caspian FastAPI backend on http://127.0.0.1:8010 ..."
(cd "${ROOT_DIR}" && PYTHONPATH="${ROOT_DIR}" "${PYTHON_BIN}" -m uvicorn api.server:app --host 127.0.0.1 --port 8010) &
API_PID=$!

trap 'kill ${API_PID} 2>/dev/null || true' EXIT

echo "Starting Caspian Minimalist UI on http://localhost:5173 ..."
cd "${ROOT_DIR}/ui"
npm run dev
