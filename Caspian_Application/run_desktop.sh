#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [ ! -f "${ROOT_DIR}/ui/dist/index.html" ]; then
  echo "Building Caspian UI..."
  (cd "${ROOT_DIR}/ui" && npm run build)
fi

if [ ! -d "${ROOT_DIR}/desktop/node_modules/electron" ]; then
  echo "Installing Electron runtime..."
  (cd "${ROOT_DIR}/desktop" && npm install --no-audit --no-fund)
fi

echo "Launching CASPIAN Desktop App..."
unset ELECTRON_RUN_AS_NODE
cd "${ROOT_DIR}/desktop"
exec npm start
