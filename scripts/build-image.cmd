@echo off
rem Windows 包装：把仓库路径转成 WSL 路径，再调用 scripts/build-image.sh
rem 用法：scripts\build-image.cmd -t v1.0.0
setlocal enabledelayedexpansion

set "REPO_WIN=%~dp0.."

set "REPO_WSL="
for /f "usebackq delims=" %%i in (`wsl.exe wslpath -a "%REPO_WIN%" 2^>nul`) do set "REPO_WSL=%%i"

if not defined REPO_WSL (
    echo [build] 调用 wsl.exe 失败，或 WSL 里没装 Ubuntu。请直接在 WSL 里执行：
    echo         ./scripts/build-image.sh
    exit /b 1
)

echo [build] WSL 路径：!REPO_WSL!
wsl.exe -e bash -lc "cd '!REPO_WSL!' && exec bash ./scripts/build-image.sh %*"
exit /b %ERRORLEVEL%
