@echo off
chcp 65001 >nul
cd /d "%~dp0\daily-report-skill"
for /f "tokens=*" %%i in ('powershell -NoProfile -Command "[System.Environment]::GetEnvironmentVariable('Path','Machine') + ';' + [System.Environment]::GetEnvironmentVariable('Path','User')"') do set "PATH=%%i"
echo 正在采集 Git 数据并生成日报...
node scripts/daily-report.js collect --period daily --workspace "d:/实训/sy_1"
echo.
echo 采集完成。请将上方 JSON 交给 Cursor 生成 Markdown 日报，或说「生成日报」。
pause
