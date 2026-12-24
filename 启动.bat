@echo off
setlocal
chcp 65001 >nul
pushd "%~dp0" || exit /b 1
set "PY=.venv\Scripts\python.exe"
if exist "runtime\python.exe" set "PY=runtime\python.exe"
if not exist "%PY%" goto :missing
echo 正在启动本机建模服务，请稍候。
"%PY%" -I -B -X utf8 -u "app.py" %*
set "result=%errorlevel%"
popd
if not "%result%"=="0" pause
exit /b %result%

:missing
echo 还没有安装依赖，请先双击 安装.bat。
popd
pause
exit /b 1
