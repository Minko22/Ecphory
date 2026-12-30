@echo off
setlocal
cd /d "%~dp0" || exit /b 1
if not exist ".venv\Scripts\python.exe" goto use_py
".venv\Scripts\python.exe" -I -B scripts\build_release.py
goto result
:use_py
py -3.12 -I -B scripts\build_release.py
:result
if errorlevel 1 (
  echo Could not create release. Check the messages above.
  pause
  exit /b 1
)
echo ZIP ready. Share only the new archive, never your working directory.
pause
