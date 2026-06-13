@echo off
setlocal EnableExtensions
chcp 65001 >nul

set "ROOT=%~dp0"
cd /d "%ROOT%"
title TG AI Userbot Launcher

set "PYTHON=%ROOT%.venv311\Scripts\python.exe"
set "PS=powershell.exe -NoProfile -ExecutionPolicy Bypass"
set "SETTINGS=%ROOT%config_ui_py\settings.env"
set "SETTINGS_EXAMPLE=%ROOT%config_ui_py\settings.env.example"

if not exist "%PYTHON%" (
    echo [ERROR] Python was not found:
    echo %PYTHON%
    echo.
    echo Create or restore the .venv311 environment first.
    pause
    exit /b 1
)

if not exist "%ROOT%logs" mkdir "%ROOT%logs" >nul 2>nul

if not exist "%SETTINGS%" if exist "%SETTINGS_EXAMPLE%" (
    copy /Y "%SETTINGS_EXAMPLE%" "%SETTINGS%" >nul
    echo Created config_ui_py\settings.env from example.
    echo Open the config UI before the first launch if you want to edit settings.
    echo.
)

:menu
cls
echo ============================
echo TG AI Userbot - Start Menu
echo ============================
echo.
echo [1] Open config UI
echo [2] Start bot in this console
echo [3] Start bot in 2 new windows
echo [4] Start bot detached
echo [5] Stop running bot
echo [6] Open logs folder
echo [Q] Exit
echo.
choice /c 123456Q /n /m "Select action: "

if errorlevel 7 goto end
if errorlevel 6 goto open_logs
if errorlevel 5 goto stop_bot
if errorlevel 4 goto start_detached
if errorlevel 3 goto start_dual
if errorlevel 2 goto start_console
if errorlevel 1 goto open_config
goto menu

:open_config
if not exist "%ROOT%config_ui_py\app.py" (
    echo [ERROR] config_ui_py\app.py was not found.
    pause
    goto menu
)
start "" "%PYTHON%" "%ROOT%config_ui_py\app.py"
goto menu

:start_console
cls
echo Starting bot in the current console...
echo Config source: config.py + settings.env (if present)
echo.
"%PYTHON%" -u "%ROOT%bot.py"
set "BOT_RC=%ERRORLEVEL%"
echo.
echo Bot finished with exit code: %BOT_RC%
pause
goto menu

:start_dual
cls
%PS% -File "%ROOT%start_autoreply_dual.ps1"
echo.
pause
goto menu

:start_detached
cls
%PS% -File "%ROOT%start_autoreply.ps1" -Detached
echo.
pause
goto menu

:stop_bot
cls
%PS% -File "%ROOT%stop_autoreply.ps1"
echo.
pause
goto menu

:open_logs
if not exist "%ROOT%logs" mkdir "%ROOT%logs" >nul 2>nul
start "" "%ROOT%logs"
goto menu

:end
endlocal
exit /b 0
