# Start ELIXIR Medical Dashboard API
$Root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $Root
Write-Host "[ELIXIR] Starting API from $Root"
uvicorn visualization.medical_api:app --host 127.0.0.1 --port 8000 --reload
