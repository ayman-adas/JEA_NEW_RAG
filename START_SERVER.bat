@echo off
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
set PYTHONUTF8=1
set LANG=ar_JO.UTF-8
title Eng-Guild Chatbot - Server
cd /d "%~dp0"

echo ============================================
echo   Eng-Guild Chatbot - Starting Server
echo ============================================
echo.

set "PY_BIN="
if exist ".venv\Scripts\python.exe" set "PY_BIN=.venv\Scripts\python.exe"
if exist "venv\Scripts\python.exe" set "PY_BIN=venv\Scripts\python.exe"

if "%PY_BIN%"=="" (
    echo [ERROR] Virtual environment (.venv or venv) not found. Run SETUP.bat first.
    pause
    exit /b 1
)

echo Starting on http://localhost:8000
echo.
echo   Chat UI    : http://localhost:8000
echo   Admin      : http://localhost:8000/admin/ui
echo   API docs   : http://localhost:8000/docs
echo.
echo Press CTRL+C to stop the server.
echo.

rem Make sure Ollama (the local LLM) is running; start it hidden if it is not.
echo Checking Ollama ...
powershell -NoProfile -Command "try { Invoke-WebRequest -Uri 'http://localhost:11434/api/tags' -TimeoutSec 3 -UseBasicParsing | Out-Null } catch { Start-Process 'ollama' -ArgumentList 'serve' -WindowStyle Hidden }"
echo.

rem Open the browser automatically once the server has had time to boot.
start "" powershell -NoProfile -WindowStyle Hidden -Command "Start-Sleep -Seconds 12; Start-Process 'http://localhost:8000'"

"%PY_BIN%" main.py serve --port 8000 --workers 4

echo.
echo Server stopped.
pause
