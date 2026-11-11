@echo off
chcp 65001 >nul
rem One-shot deployment script: rebuild the runtime env on a new machine/folder.
rem Requires Python 3.10+ on PATH and internet access.
rem No PyTorch needed: Whisper runs on faster-whisper (ctranslate2, ~200 MB deps).
setlocal
set "ROOT=%~dp0"
set "PY=%ROOT%.venv\Scripts\python.exe"

echo [1/3] Creating virtual environment .venv ...
python -m venv "%ROOT%.venv" || goto :err

echo [2/3] Installing faster-whisper and all dependencies (~200 MB) ...
"%PY%" -m pip install -r "%ROOT%requirements.txt" || goto :err

echo [3/3] Extracting portable ffmpeg ...
"%PY%" "%ROOT%fetch_ffmpeg.py" || goto :err

echo.
echo Setup complete! Smoke test: transcribe.bat samples\jfk.flac --model tiny --output_dir outputs
goto :eof

:err
echo.
echo Setup FAILED, check the errors above.
exit /b 1
