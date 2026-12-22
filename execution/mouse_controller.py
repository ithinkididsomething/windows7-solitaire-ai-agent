"""Windows DPI-aware mouse interaction controller using ctypes.

Supports clicking, double-clicking, smooth interpolated dragging,
and a top-left corner emergency failsafe abort.
"""

from __future__ import annotations

import ctypes
import time
from ctypes import wintypes

from config.settings import ExecutionConfig
from perception.screen_capture import enable_dpi_awareness

MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004


class FailsafeTriggered(RuntimeError):
    """Raised when the user moves the mouse cursor into the top-left abort corner."""


class MouseController:
    """Executes precise physical-pixel mouse actions on Windows."""

    def __init__(self, config: ExecutionConfig | None = None) -> None:
        self.config = config or ExecutionConfig()
        enable_dpi_awareness()
        self._user32 = ctypes.windll.user32

    def get_cursor_pos(self) -> tuple[int, int]:
        pt = wintypes.POINT()
        self._user32.GetCursorPos(ctypes.byref(pt))
        return pt.x, pt.y

    def _check_failsafe(self) -> None:
        px = self.config.failsafe_corner_px
        if px <= 0:
            return
        x, y = self.get_cursor_pos()
        if x <= px and y <= px:
            raise FailsafeTriggered(f"Mouse failsafe triggered at ({x}, {y}). Aborting execution.")

    def move_to(self, x: int, y: int) -> None:
        self._check_failsafe()
        self._user32.SetCursorPos(int(x), int(y))

    def click(self, x: int, y: int) -> None:
        self.move_to(x, y)
        time.sleep(0.02)
        self._user32.mouse_event(MOUSEEVENTF_LEFTDOWN, 0, 0, 0, 0)
        time.sleep(self.config.click_hold_seconds)
        self._user32.mouse_event(MOUSEEVENTF_LEFTUP, 0, 0, 0, 0)

    def double_click(self, x: int, y: int) -> None:
        self.click(x, y)
        time.sleep(0.07)
        self.click(x, y)

    def drag(self, start_x: int, start_y: int, end_x: int, end_y: int) -> None:
        self.move_to(start_x, start_y)
        time.sleep(0.04)
        self._user32.mouse_event(MOUSEEVENTF_LEFTDOWN, 0, 0, 0, 0)
        time.sleep(0.05)

        steps = max(2, self.config.drag_steps)
        step_sleep = self.config.drag_duration_seconds / steps
        for i in range(1, steps + 1):
            t = i / steps
            ix = int(start_x + (end_x - start_x) * t)
            iy = int(start_y + (end_y - start_y) * t)
            self.move_to(ix, iy)
            time.sleep(step_sleep)

        time.sleep(0.04)
        self._user32.mouse_event(MOUSEEVENTF_LEFTUP, 0, 0, 0, 0)
