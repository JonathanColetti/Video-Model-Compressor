@echo off
rem Double-click this file on Windows.
cd /d "%~dp0"
set "PY=..\..\..\python_embeded\python.exe"
if exist "%PY%" ("%PY%" setup_magi2_lite.py %*) else (python setup_magi2_lite.py %*)
pause
