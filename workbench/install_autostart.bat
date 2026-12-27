@echo off
setlocal
cd /d "%~dp0"
echo [workbench] installing autostart (current user) ...
py -3 "%~dp0workbench.py" --install-autostart
echo.
pause
