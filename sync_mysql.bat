@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
echo ========================================
echo   同步 RAG 原数据到 MySQL (yingjianzhushou)
echo ========================================
echo.
python sync_mysql.py %*
pause
