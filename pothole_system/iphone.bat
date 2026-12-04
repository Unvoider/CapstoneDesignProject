@echo off
chcp 65001 > nul
set PYTHONIOENCODING=utf-8
set PYTHONDONTWRITEBYTECODE=1
cd /d "%~dp0"
".venv\Scripts\python.exe" -m pothole iphone %*
pause
