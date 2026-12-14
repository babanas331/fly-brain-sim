@echo off
chcp 65001 >nul
title Sinek Beyni Deney Programi
cd /d "%~dp0"
"%~dp0..\venv3d\Scripts\python.exe" -I "%~dp0deney.py"
echo.
pause
