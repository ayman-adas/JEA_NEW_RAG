@echo off
chcp 65001 >nul
title Eng-Guild Chatbot - Setup
cd /d "%~dp0"

echo ============================================
echo   Eng-Guild Chatbot - First Time Setup
echo ============================================
echo.
echo This prepares the Python environment.
echo Only needed once, or when you move the folder
echo to a different machine.
echo.

if exist "venv\Scripts\python.exe" goto :have_venv

echo [1/3] Creating the virtual environment ...
py -3.11 -m venv venv
if errorlevel 1 (
    echo.
    echo [ERROR] Python 3.11 was not found.
    echo Install it from https://www.python.org/downloads/release/python-3119/
    echo and tick "Add python.exe to PATH" during installation.
    pause
    exit /b 1
)

:have_venv
echo [2/3] Installing the libraries (this takes several minutes) ...
"venv\Scripts\python.exe" -m pip install --upgrade pip
"venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
    echo.
    echo [ERROR] Installing the libraries failed.
    echo Make sure "Microsoft Visual C++ Redistributable 2015-2022 (x64)" is installed:
    echo   https://aka.ms/vs/17/release/vc_redist.x64.exe
    pause
    exit /b 1
)

echo.
echo [3/3] Checking that everything imports ...
"venv\Scripts\python.exe" -c "import torch, chromadb, transformers, sentence_transformers, fastapi; print('OK - all libraries loaded')"
if errorlevel 1 (
    echo.
    echo [WARNING] Some libraries failed to load.
    echo Install the Visual C++ Redistributable, then run this file again:
    echo   https://aka.ms/vs/17/release/vc_redist.x64.exe
    pause
    exit /b 1
)

echo.
echo ============================================
echo   Setup finished successfully.
echo.
echo   Next step: double-click BUILD_INDEX.bat
echo   (once) then START_SERVER.bat.
echo ============================================
pause
