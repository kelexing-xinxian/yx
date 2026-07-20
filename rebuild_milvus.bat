@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
echo ========================================
echo   重建 Milvus 向量库
echo   请先停止 Web 界面 (app.py)
echo ========================================
echo.
python rebuild_milvus.py -y
pause
