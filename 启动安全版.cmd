@echo off
setlocal
cd /d "%~dp0" || exit /b 1
if not exist ".venv\Scripts\python.exe" goto missing_venv
set "SAFE_DIR=%TEMP%\ecphory-safe-%RANDOM%-%RANDOM%"
mkdir "%SAFE_DIR%\workspace" >nul 2>&1
set "CE_DATA_DIR=%SAFE_DIR%"
set "CE_WORKSPACE_DIR=%SAFE_DIR%\workspace"
set "CE_SAFE_MODE=1"
set "CE_SEED_WORKSPACE=0"
echo Ecphory (Safe Isolated Mode) - http://127.0.0.1:8766/
echo Isolated temp sandbox: your personal chats, memories, and folders are completely unreachable.
echo Keep this window open while using Safe Mode. Press Ctrl+C to stop and wipe temp data.
".venv\Scripts\python.exe" -m uvicorn apps.assistant.api:app --host 127.0.0.1 --port 8766
set "EXIT_CODE=%ERRORLEVEL%"
if exist "%SAFE_DIR%" rmdir /s /q "%SAFE_DIR%" >nul 2>&1
if not "%EXIT_CODE%"=="0" pause
exit /b %EXIT_CODE%
:missing_venv
echo Python virtual environment (.venv) not found.
echo Run the following commands in PowerShell first:
echo   py -3.12 -m venv .venv
echo   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
pause
exit /b 1
