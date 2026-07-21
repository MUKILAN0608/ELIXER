@echo off
cd /d "%~dp0.."
echo [ELIXIR] Starting API from %CD%
uvicorn visualization.medical_api:app --host 127.0.0.1 --port 8000 --reload
