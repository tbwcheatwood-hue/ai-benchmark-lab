@echo off
REM AI Benchmark Lab - install / setup (Windows)
setlocal
cd /d "%~dp0.."
echo == AI Benchmark Lab installer ==
python --version >nul 2>&1
if errorlevel 1 (
  echo ERROR: Python ^>=3.10 is required and must be on PATH.
  exit /b 1
)
python -c "import sqlite3; print('sqlite3 OK', sqlite3.sqlite_version)"
if not exist data mkdir data
if not exist exports mkdir exports
python -c "from backend import db; db.init_db(); print('database initialized')"
echo.
echo Installation complete. Start with scripts\start.bat or: python run.py
endlocal