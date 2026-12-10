#!/usr/bin/env bash
# IA-ESP / Risk Radar on macOS / Linux: first-time setup, then start the web app.
#   bash chay_web.sh          (port 8000)
#   bash chay_web.sh 8080
set -euo pipefail
cd "$(dirname "$0")"
PORT="${1:-8000}"
PY="$(command -v python3.13 || command -v python3 || command -v python)"

if [ ! -f .venv/.cai_xong ]; then
  echo "[1/3] Tạo môi trường Python riêng trong .venv ..."
  [ -x .venv/bin/python ] || "$PY" -m venv .venv
  echo "[2/3] Cài thư viện đúng phiên bản đã dùng (lần đầu, 2-5 phút, cần Internet) ..."
  .venv/bin/python -m pip install --upgrade pip --quiet
  .venv/bin/python -m pip install -r requirements-web.txt --quiet
  .venv/bin/python -m pip install --no-deps -e . --quiet
  echo ok > .venv/.cai_xong
fi

echo "[3/3] Web chạy tại http://127.0.0.1:$PORT   (API: http://127.0.0.1:$PORT/docs). Ctrl+C để tắt."
( sleep 5; (command -v xdg-open >/dev/null && xdg-open "http://127.0.0.1:$PORT") || (command -v open >/dev/null && open "http://127.0.0.1:$PORT") || true ) >/dev/null 2>&1 &
exec .venv/bin/iaesp serve --port "$PORT"
