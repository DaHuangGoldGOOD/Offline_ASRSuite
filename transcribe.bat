@echo off
chcp 65001 >nul
rem Whisper CLI passthrough: forwards all args to the venv-installed whisper.
rem Usage: transcribe.bat audio_file [whisper options...]
rem Example: transcribe.bat samples\jfk.flac --model tiny --output_dir outputs
setlocal
set "WHISPER=%~dp0.venv\Scripts\whisper.exe"
if not exist "%WHISPER%" (
    echo Legacy whisper CLI is not installed ^(it needs the optional openai-whisper package^).
    echo Install it with: .venv\Scripts\pip install openai-whisper
    echo Or use the GUI: gui.py ^(it uses faster-whisper and downloads models automatically^).
    exit /b 1
)
if "%~1"=="" (
    echo Usage: transcribe.bat audio_file [whisper options...]
    echo Example: transcribe.bat samples\jfk.flac --model tiny --output_dir outputs
    exit /b 1
)
"%WHISPER%" %*
