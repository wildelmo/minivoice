@echo off
setlocal
set "PY=%~dp0.venv\Scripts\pythonw.exe"
if not exist "%PY%" set "PY=%~dp0..\.venv\Scripts\pythonw.exe"
if not exist "%PY%" (
  echo Follow the Python setup in README.md before starting RC2 Studio.
  pause
  exit /b 1
)
start "" /d "%~dp0." "%PY%" -B -m minivoice2 --studio %*
