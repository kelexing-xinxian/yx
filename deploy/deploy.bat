@echo off
chcp 65001 >nul 2>&1
cd /d "%~dp0\.."

REM Add Docker Desktop to PATH if missing
if exist "C:\Program Files\Docker\Docker\resources\bin" (
    set "PATH=C:\Program Files\Docker\Docker\resources\bin;%PATH%"
)

echo ========================================
echo   Hardware RAG - Docker Deploy
echo   App + MySQL + Milvus
echo ========================================
echo(

where docker >nul 2>&1
if errorlevel 1 (
    echo ERROR: Docker not found. Install Docker Desktop and retry.
    if /i not "%~1"=="--no-pause" pause
    exit /b 1
)

docker compose version >nul 2>&1
if errorlevel 1 (
    echo ERROR: docker compose not available. Update Docker Desktop.
    if /i not "%~1"=="--no-pause" pause
    exit /b 1
)

if not exist ".env" (
    if exist ".env.docker.example" (
        echo Copying .env.docker.example to .env ...
        copy /Y ".env.docker.example" ".env" >nul
        echo Edit .env and set DEEPSEEK_API_KEY, then rerun deploy.
        if /i not "%~1"=="--no-pause" pause
        exit /b 1
    ) else if exist ".env.production" (
        echo Using .env.production as .env ...
        copy /Y ".env.production" ".env" >nul
    ) else (
        echo ERROR: missing .env - copy .env.docker.example first.
        if /i not "%~1"=="--no-pause" pause
        exit /b 1
    )
)

echo [1/3] Building image ...
docker compose build
if errorlevel 1 (
    echo Build failed.
    if /i not "%~1"=="--no-pause" pause
    exit /b 1
)

echo(
echo [2/3] Starting stack (MySQL + Milvus + App) ...
docker compose up -d
if errorlevel 1 (
    echo Start failed.
    if /i not "%~1"=="--no-pause" pause
    exit /b 1
)

echo(
echo [3/3] Waiting for app (first boot may take 1-3 min for BGE model) ...
timeout /t 15 /nobreak >nul

echo(
echo === Deploy Complete ===
echo URL: http://localhost:7860
echo Logs: docker compose logs -f app
echo Stop: docker compose down
echo(
if /i not "%~1"=="--no-pause" pause
