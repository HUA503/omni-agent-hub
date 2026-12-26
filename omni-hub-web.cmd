@echo off
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
set PYTHONPATH=%~dp0src;%PYTHONPATH%
python -m omni_agent_hub serve --port 8765 --open %*
if errorlevel 1 pause
