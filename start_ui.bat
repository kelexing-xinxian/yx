@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
echo ========================================
echo   硬件说明书 RAG 知识库 - Web 界面
echo ========================================
echo.
python app.py
pause
