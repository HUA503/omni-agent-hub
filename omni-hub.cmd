@echo off
setlocal
set PYTHONUTF8=1
set PYTHONPATH=%~dp0src;%PYTHONPATH%
python -m omni_agent_hub %*
