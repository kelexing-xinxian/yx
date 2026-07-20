@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
echo ========================================
echo   MySQL 初始化 (yingjianzhushou)
echo ========================================
echo.
python setup_mysql.py --sync %*
pause
