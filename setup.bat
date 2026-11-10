@echo off
chcp 65001 >nul
rem One-shot deployment script: rebuild the runtime env on a new machine/folder.
rem Requires Python 3.10+ on PATH and internet access.
rem Installs CUDA 12.6 PyTorch (~2.9 GB). For CPU-only machines replace step 2 with: pip install torch
setlocal
set "ROOT=%~dp0"
set "PY=%ROOT%.venv\Scripts\python.exe"

echo [1/4] Creating virtual environment .venv ...
python -m venv "%ROOT%.venv" || goto :err

echo [2/4] Installing PyTorch 2.9.1 CUDA 12.6 (~2.9 GB, please wait) ...
"%PY%" -m pip install filelock typing-extensions sympy mpmath networkx jinja2 fsspec setuptools wheel || goto :err
"%PY%" -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu126 || goto :err

echo [3/4] Installing Whisper and server dependencies ...
"%PY%" -m pip install -r "%ROOT%requirements.txt" || goto :err

echo [4/4] Extracting portable ffmpeg ...
"%PY%" "%ROOT%fetch_ffmpeg.py" || goto :err

echo.
echo Setup complete! Smoke test: transcribe.bat samples\jfk.flac --model tiny --output_dir outputs
goto :eof

:err
echo.
echo Setup FAILED, check the errors above.
exit /b 1
