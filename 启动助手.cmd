@echo off
setlocal
cd /d "%~dp0" || exit /b 1
if not exist ".venv\Scripts\python.exe" goto setup
".venv\Scripts\python.exe" -c "import fastapi, httpx, pydantic, uvicorn" >nul 2>&1
if errorlevel 1 goto setup
goto start

:setup
echo Ecphory - First run
echo Install the required Python packages into .venv in this folder?
echo This may download packages. No AI model is included.
choice /C YN /M "Continue"
if not "%ERRORLEVEL%"=="1" exit /b 1
if exist ".venv\Scripts\python.exe" goto install
py -3.12 -V >nul 2>&1
if errorlevel 1 goto use_python
py -3.12 -m venv .venv
if errorlevel 1 goto failed
goto install
:use_python
python -c "import sys; sys.exit(sys.version_info[:2] != (3,12))" >nul 2>&1
if errorlevel 1 goto missing_python
python -m venv .venv
if errorlevel 1 goto failed
:install
".venv\Scripts\python.exe" -m pip --disable-pip-version-check install -r requirements.txt
if errorlevel 1 goto failed

:start
set "CE_DATA_DIR=%~dp0data"
set "CE_WORKSPACE_DIR=%~dp0data\workspace"
set "CE_SAFE_MODE=0"
echo Ecphory - normal mode. Open the URL printed by Uvicorn once it is running.
if not exist "data\assistant.db" echo First run: creating your own local database in data\...
echo Keep this window open. Press Ctrl+C to stop.
".venv\Scripts\python.exe" -m uvicorn apps.assistant.api:app --host 127.0.0.1 --port 8765
if errorlevel 1 goto failed
exit /b 0

:missing_python
echo Install Python 3.12 with the Python launcher, then run this file again.
pause
exit /b 1
:failed
echo Ecphory could not start. See the messages above.
pause
exit /b 1
