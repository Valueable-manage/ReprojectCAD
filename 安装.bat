@echo off
setlocal
chcp 65001 >nul
pushd "%~dp0" || exit /b 1
set "PY=py -3.12"
%PY% --version >nul 2>nul || set "PY=python"
%PY% -c "import sys; sys.exit(sys.version_info[:2] != (3, 12))" 2>nul
if errorlevel 1 goto :nopython
echo [1/3] 创建 Python 环境
if not exist ".venv\Scripts\python.exe" %PY% -m venv .venv
if errorlevel 1 goto :failed
rem lets the isolated CAD process find the "core" package
> ".venv\Lib\site-packages\project-root.pth" echo ..\..\..
echo [2/3] 安装程序依赖
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto :failed
echo [3/3] 安装 CAD 内核，约 1 GB，请耐心等待
".venv\Scripts\python.exe" -m pip install --no-deps --upgrade --target "runtime\cad-packages" -r requirements-cad.txt
if errorlevel 1 goto :failed
echo 安装完成，请双击 启动.bat
popd
pause
exit /b 0

:nopython
echo 没有找到 Python 3.12。请先从 python.org 安装 64 位 Python 3.12，再运行本文件。
popd
pause
exit /b 1

:failed
echo 安装没有完成，请查看上面的错误信息。
popd
pause
exit /b 1
