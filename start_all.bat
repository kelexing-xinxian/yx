@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8

echo ========================================
echo   硬件说明书 RAG - 一键启动（本地模式）
echo   Milvus Lite + Gradio Web UI
echo ========================================
echo.

REM --- Step 1: .env ---
if not exist ".env" (
    if exist ".env.example" (
        echo [1/5] 未找到 .env，从 .env.example 复制...
        copy /Y ".env.example" ".env" >nul
        echo       请编辑 .env 填写 API Key 与 MySQL 密码后重新运行
    ) else (
        echo 错误：缺少 .env 和 .env.example
        pause
        exit /b 1
    )
) else (
    echo [1/5] 已找到 .env
)

REM --- Step 2: data dirs ---
echo [2/5] 初始化数据目录...
python -c "from config.settings import ensure_dirs; ensure_dirs()" 2>nul
if errorlevel 1 (
    if not exist "data" mkdir data
    if not exist "data\raw" mkdir data\raw
    if not exist "data\markdown" mkdir data\markdown
    if not exist "data\chunks" mkdir data\chunks
    if not exist "data\memory" mkdir data\memory
)

REM --- Step 3: port check ---
echo [3/5] 检查端口 7860...
netstat -aon 2>nul | findstr /R /C:":7860 .*LISTENING" >nul
if not errorlevel 1 (
    echo       警告：7860 端口已被占用（可能是旧进程占用 Milvus Lite 锁）
    echo       可运行 stop_all.bat 停止旧进程后重试
    echo.
)

REM --- Step 4: project doctor ---
echo [4/5] 运行项目自检...
python project_doctor.py
if errorlevel 1 (
    echo.
    echo 自检发现错误，请按上方提示修复后再启动。
    pause
    exit /b 1
)

REM --- Step 5: start app ---
echo.
echo [5/5] 启动 Web 服务...
echo 访问地址: http://localhost:7860
echo 按 Ctrl+C 停止服务
echo.
python app.py
pause
