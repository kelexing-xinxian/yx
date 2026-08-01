@echo off
chcp 65001 >nul
cd /d "%~dp0"

echo ========================================
echo   停止硬件说明书 RAG 本地服务
echo ========================================
echo.

set FOUND=0
for /f "tokens=5" %%a in ('netstat -aon 2^>nul ^| findstr /R /C:":7860 .*LISTENING"') do (
    echo 终止占用 7860 端口的进程 PID=%%a
    taskkill /F /PID %%a >nul 2>&1
    set FOUND=1
)

if "%FOUND%"=="0" (
    echo 未发现占用 7860 端口的进程。
) else (
    echo 已停止。
)

echo.
pause
