@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Follow the Python setup in README.md before starting Mini Voice.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -B -m minivoice --open
if errorlevel 1 pause
