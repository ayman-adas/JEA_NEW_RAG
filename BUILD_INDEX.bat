@echo off
chcp 65001 >nul
title Eng-Guild Chatbot - Build Knowledge Base
cd /d "%~dp0"

echo ============================================
echo   Building the Knowledge Base (Index)
echo ============================================
echo.

if not exist "venv\Scripts\python.exe" (
    echo [ERROR] venv not found. Run SETUP.bat first.
    pause
    exit /b 1
)

echo This reads your documents from:
echo   data\texts\        (.txt / .md)
echo   data\output_dir\   (pre-parsed .md of the PDFs)
echo.
echo PDFs are already pre-parsed, so the vision model is NOT needed here.
echo It can take a while the first time (embeddings are computed on CPU).
echo.

"venv\Scripts\python.exe" main.py ingest-kb

echo.
echo ============================================
echo Done. Now run START_SERVER.bat
echo ============================================
pause
