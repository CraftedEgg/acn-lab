@echo off
setlocal
cd /d "%~dp0"
py -3 workbench.py --open %*
pause
