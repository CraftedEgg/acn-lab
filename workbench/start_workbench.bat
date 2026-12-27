@echo off
setlocal
cd /d "%~dp0"
py -3 -c "import flask, psutil" >nul 2>&1
if errorlevel 1 (
  echo [workbench] installing flask / psutil ...
  py -3 -m pip install --disable-pip-version-check flask psutil
)
start "" pyw -3 "%~dp0workbench.py" --open
echo [workbench] dashboard: http://127.0.0.1:8765  (started in background)
timeout /t 2 >nul
