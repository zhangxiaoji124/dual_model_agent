$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

if (-not (Test-Path .\.venv)) {
  python -m venv .venv
}

.\.venv\Scripts\python -m pip install -r requirements.txt
$env:API_HOST = if ($env:API_HOST) { $env:API_HOST } else { "127.0.0.1" }
$env:API_PORT = if ($env:API_PORT) { $env:API_PORT } else { "8000" }
.\.venv\Scripts\python -m uvicorn main:app --host $env:API_HOST --port $env:API_PORT --reload
