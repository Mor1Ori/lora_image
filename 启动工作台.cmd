@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv-backend\Scripts\python.exe" (
  echo Python environment missing. See docs\image_backend.md.
  pause
  exit /b 1
)
echo LoRA Studio - http://127.0.0.1:8000/
echo Keep this window open while using the studio. Press Ctrl+C to stop.
".venv-backend\Scripts\python.exe" -m backend --open
if errorlevel 1 pause
