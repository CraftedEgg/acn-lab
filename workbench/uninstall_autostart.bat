@echo off
setlocal
cd /d "%~dp0"
py -3 "%~dp0workbench.py" --uninstall-autostart
echo.
pause
