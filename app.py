"""AI 三维建模助手 —— 启动入口

    python app.py            在默认浏览器中打开本机界面
    python app.py --desktop  打开桌面窗口（需要 pywebview 和 WebView2）
    python app.py --port 8800
"""
from __future__ import annotations

import argparse
import socket
import sys
import threading
import time
import webbrowser

REQUIRED = {"fastapi": "fastapi", "uvicorn": "uvicorn", "ezdxf": "ezdxf", "multipart": "python-multipart",
            "pydantic": "pydantic"}


def _check_dependencies() -> None:
    missing = []
    for module, package in REQUIRED.items():
        try:
            __import__(module)
        except ImportError:
            missing.append(package)
    if missing:
        print("缺少依赖：" + ", ".join(missing))
        print("请完整解压 Windows 离线包后双击 启动.bat。源码环境依赖见 requirements.txt。")
        sys.exit(1)


def _free_port(preferred: int) -> int:
    for port in [preferred] + list(range(preferred + 1, preferred + 50)):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    raise SystemExit("找不到可用端口")


class _WindowApi:
    """Functions the page can call in the desktop window (window.pywebview.api.*)."""

    def __init__(self):
        self._window = None  # underscore: not exposed to JavaScript

    def toggle_fullscreen(self) -> bool:
        if self._window is not None:
            self._window.toggle_fullscreen()
        return True


def main() -> None:
    parser = argparse.ArgumentParser(description="AI 三维建模助手")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--browser", action="store_true", help="在默认浏览器中打开（默认）")
    mode.add_argument("--desktop", action="store_true", help="使用本机 WebView2 桌面窗口")
    mode.add_argument("--no-open", action="store_true", help="只启动服务，不打开界面")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    _check_dependencies()
    import uvicorn

    from core import APP_NAME, APP_VERSION
    from core.server import app

    port = _free_port(args.port)
    url = f"http://127.0.0.1:{port}/"
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))

    print(f"{APP_NAME} v{APP_VERSION}")
    print(f"本机地址：{url}  （如果没有自动打开，请复制到 Edge 或 Chrome）", flush=True)
    print("运行期间请保留此窗口，按 Ctrl+C 可停止服务。", flush=True)

    def open_browser():
        while not server.started and not server.should_exit:
            time.sleep(0.05)
        if server.started:
            webbrowser.open(url)

    if not args.desktop:
        if not args.no_open:
            threading.Thread(target=open_browser, daemon=True).start()
        server.run()
        return

    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while thread.is_alive() and not server.started:
        time.sleep(0.05)
    if not server.started:
        raise SystemExit("本机服务启动失败，请检查端口或文件权限。")
    try:
        import webview

        webview.settings["ALLOW_DOWNLOADS"] = True
        js_api = _WindowApi()
        js_api._window = webview.create_window(APP_NAME, url, width=1480, height=920,
                                               min_size=(1200, 760), background_color="#E9ECEB", text_select=True,
                                               js_api=js_api)
        webview.start(gui="edgechromium" if sys.platform == "win32" else None)
    except Exception as exc:  # e.g. WebView2 runtime missing
        print(f"桌面窗口启动失败（{exc}），改用浏览器打开")
        open_browser()
        thread.join()
    finally:
        server.should_exit = True


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("本机服务已停止。")
