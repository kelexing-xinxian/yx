@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
echo ========================================
echo   讯飞星火 T2 硬件助手 - 前端界面
echo ========================================
echo.
python app.py
pause
