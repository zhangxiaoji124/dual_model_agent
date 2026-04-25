#!/usr/bin/env bash
# 批次 1：雛形；Windows 可於 Git Bash / WSL 執行，或直接用 PowerShell 啟動 uvicorn
set -euo pipefail
cd "$(dirname "$0")"
python -m venv .venv
# shellcheck disable=SC1091
source .venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --host "${API_HOST:-0.0.0.0}" --port "${API_PORT:-8000}"
