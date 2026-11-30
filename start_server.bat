@echo off
chcp 65001 >nul
rem Offline ASR HTTP API launcher: runs server.py with the venv interpreter.
rem DO NOT double-click server.py: it opens with the system Python, which
rem lacks sherpa-onnx, and the console flashes away on the import error.
rem Always launch the server through this script (keeps tracebacks visible).
setlocal
set "ROOT=%~dp0"
set "PY=%ROOT%.venv\Scripts\python.exe"

if not exist "%PY%" (
    echo .venv not found. Run setup.bat first.
    pause
    exit /b 1
)

echo Starting Offline ASR HTTP API (Ctrl+C to stop) ...
"%PY%" server.py %*
if errorlevel 1 (
    echo.
    echo Server exited with an error. See the traceback above.
    pause
)
