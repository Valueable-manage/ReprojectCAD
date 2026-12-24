@echo off
setlocal
chcp 65001 >nul
pushd "%~dp0" || exit /b 1
set "PY=.venv\Scripts\python.exe"
if exist "runtime\python.exe" set "PY=runtime\python.exe"
if exist "runtime\python.exe" goto :run
if exist ".venv\installed.txt" goto :run

rem first start, or an installation that did not finish
set "BASE=py -3.12"
%BASE% --version >nul 2>nul || set "BASE=python"
%BASE% -c "import sys; sys.exit(sys.version_info[:2] != (3, 12) or sys.maxsize < 2**32)" >nul 2>nul
if errorlevel 1 goto :nopython
echo 首次启动需要联网安装依赖，约占 3 GB 磁盘空间，请耐心等待。
echo [1/3] 创建 Python 环境
if not exist "%PY%" %BASE% -m venv .venv
if errorlevel 1 goto :failed
rem lets the isolated CAD process find the "core" package
> ".venv\Lib\site-packages\project-root.pth" echo ..\..\..
echo [2/3] 安装程序依赖
"%PY%" -m pip install -r requirements.txt
if errorlevel 1 goto :failed
echo [3/3] 安装 CAD 内核
"%PY%" -m pip install --no-deps --upgrade --target "runtime\cad-packages" -r requirements-cad.txt
if errorlevel 1 goto :failed
> ".venv\installed.txt" echo ok

:run
echo 正在启动本机建模服务，请稍候。
"%PY%" -I -B -X utf8 -u "app.py" %*
set "result=%errorlevel%"
popd
if not "%result%"=="0" pause
exit /b %result%

:nopython
echo 没有找到 64 位 Python 3.12。请先从 python.org 安装，再双击本文件。
popd
pause
exit /b 1

:failed
echo 安装没有完成，请检查网络后重新双击本文件，会接着安装。
popd
pause
exit /b 1
