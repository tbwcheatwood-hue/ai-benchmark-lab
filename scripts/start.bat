@echo off
REM AI Benchmark Lab - start (Windows)
setlocal
cd /d "%~dp0.."
if "%HOST%"=="" set HOST=127.0.0.1
if "%PORT%"=="" set PORT=8787
echo Starting AI Benchmark Lab on http://%HOST%:%PORT%
python run.py --host %HOST% --port %PORT%
endlocal