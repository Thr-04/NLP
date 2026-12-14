@echo off
cd /d "%~dp0"
"%~dp0.venv\Scripts\python.exe" -u -X utf8 "%~dp0demo_app.py"
pause
