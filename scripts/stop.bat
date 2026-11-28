@echo off
REM AI Benchmark Lab - stop (Windows)
REM The server runs in the foreground in start.bat; press Ctrl+C in that window to stop.
REM To stop a background/lingering python run.py process:
setlocal
cd /d "%~dp0.."
for /f "tokens=2" %%p in ('tasklist /fi "imagename eq python.exe" /fo list ^| findstr /i "PID"') do (
  echo Consider stopping python PID %%p if it is the AI Benchmark Lab server.
)
echo Use Ctrl+C in the server window, or close it, to stop the server.
endlocal