"""Drivers that execute the generated PML in AM12.

SimDriver   – demo mode: no AM12 needed. Commands are "typed" with realistic timing and
              the browser renders a simulated AM12 Design window from the event stream.
LiveDriver  – drives a running AM12 Design session on this PC: each step is written to a
              small macro file and executed from the AM12 Command Window ($M/<file>), and
              screenshots of the AM12 window are streamed to the app.

The live driver needs ``pywinauto`` (pip install pywinauto) and an open AM12 Design session
with the Command Window visible (Display > Command Line). It has not been tested against a
real AM12 installation yet: window titles and control names may need adjusting on site.
"""
from __future__ import annotations

import base64
import ctypes
import io
import time
from ctypes import wintypes
from pathlib import Path
from typing import Callable

Emit = Callable[[dict], None]


class DriverError(Exception):
    """User-facing (Chinese) error from a driver."""


class Cancelled(Exception):
    pass


class SimDriver:
    mode = "simulate"

    def __init__(self, speed: float = 1.0):
        self.speed = max(0.2, float(speed))
        self.tempo = 1.0     # >1 for big plans (set by the job)

    def _sleep(self, seconds: float, cancelled: Callable[[], bool]):
        end = time.monotonic() + seconds / self.speed
        while time.monotonic() < end:
            if cancelled():
                raise Cancelled()
            time.sleep(max(0.0, min(0.05, end - time.monotonic())))

    def connect(self, emit: Emit, cancelled: Callable[[], bool]) -> dict:
        self._sleep(0.3, cancelled)
        return {"title": "AM12 Design · 模拟环境", "project": "DEMO", "user": "DESIGNER", "mdb": "/DEMO-OUTFIT"}

    def run_step(self, index: int, step: dict, emit: Emit, cancelled: Callable[[], bool]) -> None:
        # one part is on the screen for a moment only; the job sets the tempo so that the whole
        # model is built in a few seconds, however many parts it has
        each = 0.4 / max(self.tempo, 0.1) / max(len(step["commands"]), 1)
        for cmd in step["commands"]:
            emit({"type": "cmd", "text": cmd, "dur": int(each / self.speed * 1000)})
        self._sleep(0.4 / max(self.tempo, 0.1), cancelled)

    def frame(self) -> str | None:
        return None

    def focus(self, equipment: str) -> str:
        return "演示模式：模型在左侧模拟 AM12 视图中查看"

    def close(self) -> None:
        pass


class _RECT(ctypes.Structure):
    _fields_ = [("left", wintypes.LONG), ("top", wintypes.LONG), ("right", wintypes.LONG), ("bottom", wintypes.LONG)]


class LiveDriver:
    mode = "live"

    def __init__(self, settings: dict, job_id: str = "manual"):
        am = settings["am12"]
        self.title_kw = (am.get("window_title") or "AVEVA").lower()
        self.macro_dir = Path(am.get("macro_dir") or r"C:\AI2D3D\macros")
        self.job_id = job_id
        self.win = None
        self.cmd_input = None

    # ---------------------------------------------------------------- connection
    def connect(self, emit: Emit | None = None, cancelled: Callable[[], bool] = lambda: False) -> dict:
        try:
            from pywinauto import Desktop
        except ImportError as exc:
            raise DriverError("真实 AM12 模式需要安装 pywinauto：在命令行运行  pip install pywinauto") from exc
        try:
            wins = [w for w in Desktop(backend="uia").windows(visible_only=True)
                    if self.title_kw in (w.window_text() or "").lower()]
        except Exception as exc:
            raise DriverError(f"枚举窗口失败：{exc}") from exc
        if not wins:
            raise DriverError(f"未找到 AM12 窗口（标题包含“{self.title_kw}”）。请先启动 AM12 Design 并打开项目。")
        self.win = wins[0]
        self.cmd_input = self._find_command_input()
        if self.cmd_input is None:
            raise DriverError("找到了 AM12 窗口，但没有找到命令窗口。请在 AM12 中打开 Display → Command Line 后重试。")
        try:
            self.macro_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise DriverError(f"无法创建宏文件目录 {self.macro_dir}：{exc}") from exc
        return {"title": self.win.window_text(), "project": "", "user": "", "mdb": ""}

    def _find_command_input(self):
        try:
            candidates = []
            for ctrl in self.win.descendants():
                text = (ctrl.window_text() or "").lower()
                if "command" in text or "命令" in text:
                    edits = ctrl.descendants(control_type="Edit")
                    if edits:
                        candidates.append(edits[-1])  # input line sits below the output area
            return candidates[0] if candidates else None
        except Exception:
            return None

    def _send(self, text: str) -> None:
        self.win.set_focus()
        self.cmd_input.set_focus()
        try:
            self.cmd_input.set_edit_text(text)
        except Exception:
            special = "{}()+^%~"
            escaped = "".join("{" + ch + "}" if ch in special else ch for ch in text)
            self.cmd_input.type_keys(escaped, with_spaces=True)
        self.cmd_input.type_keys("{ENTER}")

    # ---------------------------------------------------------------- execution
    def run_macro_text(self, name: str, text: str) -> Path:
        path = self.macro_dir / name
        path.write_text(text, encoding="ascii", errors="replace")
        self._send(f"$M/{path}")
        return path

    def run_step(self, index: int, step: dict, emit: Emit, cancelled: Callable[[], bool]) -> None:
        if cancelled():
            raise Cancelled()
        for cmd in step["commands"]:
            emit({"type": "cmd", "text": cmd, "dur": 60})
        name = f"{self.job_id}_{index:02d}_{step['key']}.mac"
        self.run_macro_text(name, "\n".join(step["commands"]) + "\n")
        time.sleep(0.6 + 0.04 * len(step["commands"]))

    def frame(self) -> str | None:
        """JPEG screenshot of the AM12 window as base64, or None."""
        if self.win is None:
            return None
        try:
            from PIL import ImageGrab
            rect = _RECT()
            ctypes.windll.user32.GetWindowRect(self.win.handle, ctypes.byref(rect))
            if rect.right - rect.left < 50:
                return None
            img = ImageGrab.grab(bbox=(rect.left, rect.top, rect.right, rect.bottom), all_screens=True)
            if img.width > 1400:
                img = img.resize((1400, int(img.height * 1400 / img.width)))
            buf = io.BytesIO()
            img.convert("RGB").save(buf, "JPEG", quality=72)
            return base64.b64encode(buf.getvalue()).decode("ascii")
        except Exception:
            return None

    def focus(self, equipment: str) -> str:
        self._send(f"/{equipment}")
        self._send("AUTO CE")
        return f"已在 AM12 中定位到 /{equipment}"

    def close(self) -> None:
        self.win = None


def make_driver(settings: dict, speed: float, job_id: str):
    if settings["am12"].get("mode") == "live":
        return LiveDriver(settings, job_id)
    return SimDriver(speed)
