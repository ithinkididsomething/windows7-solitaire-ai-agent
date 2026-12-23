"""DPI-aware Windows screen capture and Solitaire window discovery.

Never clicks, focuses, or modifies the running game during inspection.
"""

from __future__ import annotations

import ctypes
from ctypes import wintypes
from dataclasses import dataclass
import threading

import cv2
import mss
import numpy as np

from config.settings import PerceptionConfig

_MSS_LOCAL = threading.local()


def _get_mss() -> mss.mss:
    sct = getattr(_MSS_LOCAL, "sct", None)
    if sct is None:
        sct = mss.mss()
        _MSS_LOCAL.sct = sct
    return sct


def enable_dpi_awareness() -> None:
    """Enables Per-Monitor V2 DPI awareness so window rects and captures match 1:1."""
    user32 = ctypes.windll.user32
    try:
        user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
    except Exception:
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except Exception:
            try:
                user32.SetProcessDPIAware()
            except Exception:
                pass


@dataclass(frozen=True, slots=True)
class Rect:
    left: int
    top: int
    right: int
    bottom: int

    @property
    def width(self) -> int:
        return self.right - self.left

    @property
    def height(self) -> int:
        return self.bottom - self.top

    @property
    def as_mss_monitor(self) -> dict[str, int]:
        return {
            "left": self.left,
            "top": self.top,
            "width": max(1, self.width),
            "height": max(1, self.height),
        }


@dataclass
class WindowInfo:
    hwnd: int
    pid: int
    title: str
    class_name: str
    window_rect: Rect
    client_rect: Rect
    is_minimized: bool
    is_visible: bool


@dataclass
class InspectionReport:
    solitaire_open: bool
    window: WindowInfo | None
    is_minimized: bool
    is_board_visible: bool
    screen_resolution: tuple[int, int]
    resolution_sufficient: bool
    has_dialog_open: bool
    notes: list[str]

    def summary(self) -> str:
        lines = [
            f"Solitaire open: {self.solitaire_open}",
            f"Screen resolution (physical): {self.screen_resolution[0]}x{self.screen_resolution[1]}",
        ]
        if self.window:
            lines.append(
                f"Window: {self.window.title!r} (class={self.window.class_name!r}, pid={self.window.pid}, "
                f"minimized={self.is_minimized}, client={self.window.client_rect.width}x{self.window.client_rect.height})"
            )
        lines.append(f"Board visible: {self.is_board_visible}")
        lines.append(f"Resolution sufficient: {self.resolution_sufficient}")
        lines.append(f"Dialog open: {self.has_dialog_open}")
        for note in self.notes:
            lines.append(f"  - {note}")
        return "\n".join(lines)


def get_physical_screen_size() -> tuple[int, int]:
    enable_dpi_awareness()
    user32 = ctypes.windll.user32
    return user32.GetSystemMetrics(0), user32.GetSystemMetrics(1)


def _get_window_text(hwnd: int) -> str:
    buf = ctypes.create_unicode_buffer(512)
    ctypes.windll.user32.GetWindowTextW(hwnd, buf, 512)
    return buf.value


def _get_class_name(hwnd: int) -> str:
    buf = ctypes.create_unicode_buffer(256)
    ctypes.windll.user32.GetClassNameW(hwnd, buf, 256)
    return buf.value


def _get_client_rect_screen(hwnd: int) -> Rect:
    user32 = ctypes.windll.user32
    cr = wintypes.RECT()
    user32.GetClientRect(hwnd, ctypes.byref(cr))
    tl = wintypes.POINT(cr.left, cr.top)
    br = wintypes.POINT(cr.right, cr.bottom)
    user32.ClientToScreen(hwnd, ctypes.byref(tl))
    user32.ClientToScreen(hwnd, ctypes.byref(br))
    return Rect(tl.x, tl.y, br.x, br.y)


def find_solitaire_window(config: PerceptionConfig | None = None) -> WindowInfo | None:
    """Finds the classic Windows 7 Solitaire window without interacting with it."""
    enable_dpi_awareness()
    cfg = config or PerceptionConfig()
    user32 = ctypes.windll.user32

    matches: list[WindowInfo] = []
    WNDENUMPROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    def callback(hwnd: int, _lparam: int) -> bool:
        if not user32.IsWindowVisible(hwnd):
            return True
        cls = _get_class_name(hwnd)
        title = _get_window_text(hwnd)
        is_class_match = cls in cfg.window_class_names
        is_title_match = title.strip().lower() == "solitaire" and "chrome" not in cls.lower()
        if is_class_match or is_title_match:
            wr = wintypes.RECT()
            user32.GetWindowRect(hwnd, ctypes.byref(wr))
            pid = wintypes.DWORD()
            user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
            minimized = bool(user32.IsIconic(hwnd))
            cr = Rect(0, 0, 0, 0) if minimized else _get_client_rect_screen(hwnd)
            info = WindowInfo(
                hwnd=hwnd,
                pid=pid.value,
                title=title,
                class_name=cls,
                window_rect=Rect(wr.left, wr.top, wr.right, wr.bottom),
                client_rect=cr,
                is_minimized=minimized,
                is_visible=True,
            )
            matches.append(info)
        return True

    user32.EnumWindows(WNDENUMPROC(callback), 0)
    if not matches:
        return None
    # Prefer exact window class match ('Solitaire')
    for m in matches:
        if m.class_name in cfg.window_class_names:
            return m
    return matches[0]


def has_child_dialog(solitaire_pid: int) -> bool:
    """Checks if a visible modal dialog belongs to the Solitaire process."""
    user32 = ctypes.windll.user32
    found = False
    WNDENUMPROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    def callback(hwnd: int, _lparam: int) -> bool:
        nonlocal found
        if not user32.IsWindowVisible(hwnd):
            return True
        pid = wintypes.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        if pid.value == solitaire_pid and _get_class_name(hwnd) == "#32770":
            found = True
            return False
        return True

    user32.EnumWindows(WNDENUMPROC(callback), 0)
    return found


def inspect_desktop(config: PerceptionConfig | None = None) -> InspectionReport:
    """Performs non-intrusive initial desktop inspection."""
    cfg = config or PerceptionConfig()
    screen_w, screen_h = get_physical_screen_size()
    win = find_solitaire_window(cfg)
    notes: list[str] = []

    if win is None:
        return InspectionReport(
            solitaire_open=False,
            window=None,
            is_minimized=False,
            is_board_visible=False,
            screen_resolution=(screen_w, screen_h),
            resolution_sufficient=False,
            has_dialog_open=False,
            notes=["Windows 7 Solitaire window was not found on the desktop."],
        )

    dialog = has_child_dialog(win.pid)
    if win.is_minimized:
        notes.append("Solitaire window is currently minimized; restore it to inspect the board.")
        return InspectionReport(
            solitaire_open=True,
            window=win,
            is_minimized=True,
            is_board_visible=False,
            screen_resolution=(screen_w, screen_h),
            resolution_sufficient=False,
            has_dialog_open=dialog,
            notes=notes,
        )

    cr = win.client_rect
    res_ok = cr.width >= cfg.min_board_width and cr.height >= cfg.min_board_height
    in_bounds = cr.left >= -5 and cr.top >= -5 and cr.right <= screen_w + 5 and cr.bottom <= screen_h + 5
    if not res_ok:
        notes.append(f"Window client size {cr.width}x{cr.height} is below minimum {cfg.min_board_width}x{cfg.min_board_height}.")
    if not in_bounds:
        notes.append("Part of the Solitaire window appears to be outside the visible screen bounds.")
    if dialog:
        notes.append("A dialog window appears to be open over Solitaire.")

    return InspectionReport(
        solitaire_open=True,
        window=win,
        is_minimized=False,
        is_board_visible=res_ok and in_bounds and not dialog,
        screen_resolution=(screen_w, screen_h),
        resolution_sufficient=res_ok,
        has_dialog_open=dialog,
        notes=notes,
    )


def capture_rect(rect: Rect) -> np.ndarray:
    """Captures a screen region as a BGR OpenCV numpy array."""
    enable_dpi_awareness()
    sct = _get_mss()
    shot = sct.grab(rect.as_mss_monitor)
    img = np.array(shot, dtype=np.uint8)
    return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)


def is_green_felt_board(image_bgr: np.ndarray, min_ratio: float = 0.32) -> bool:
    """Fast check (~0.2ms) whether `image_bgr` shows a green Solitaire felt table."""
    if image_bgr.size == 0:
        return False
    # Downsample to tiny thumbnail so check is <1ms even on 4K/2560x1600 frames.
    h, w = image_bgr.shape[:2]
    small = cv2.resize(image_bgr, (min(w, 160), max(1, int(h * min(w, 160) / max(1, w)))), interpolation=cv2.INTER_NEAREST)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([35, 35, 30]), np.array([95, 255, 255]))
    return float(np.mean(mask > 0)) >= min_ratio


def capture_window_printwindow(window: WindowInfo) -> np.ndarray | None:
    """Captures a window's client pixels via Win32 PrintWindow (works even if occluded)."""
    try:
        user32 = ctypes.windll.user32
        gdi32 = ctypes.windll.gdi32
        w = max(1, window.client_rect.width)
        h = max(1, window.client_rect.height)

        hwnd_dc = user32.GetWindowDC(window.hwnd)
        if not hwnd_dc:
            return None
        mem_dc = gdi32.CreateCompatibleDC(hwnd_dc)
        bmp = gdi32.CreateCompatibleBitmap(hwnd_dc, w, h)
        old_bmp = gdi32.SelectObject(mem_dc, bmp)

        PW_CLIENTONLY = 0x00000001
        PW_RENDERFULLCONTENT = 0x00000002
        ok = user32.PrintWindow(window.hwnd, mem_dc, PW_CLIENTONLY | PW_RENDERFULLCONTENT)
        if not ok:
            ok = user32.PrintWindow(window.hwnd, mem_dc, PW_CLIENTONLY)

        if not ok:
            gdi32.SelectObject(mem_dc, old_bmp)
            gdi32.DeleteObject(bmp)
            gdi32.DeleteDC(mem_dc)
            user32.ReleaseDC(window.hwnd, hwnd_dc)
            return None

        class BITMAPINFOHEADER(ctypes.Structure):
            _fields_ = [
                ("biSize", wintypes.DWORD),
                ("biWidth", wintypes.LONG),
                ("biHeight", wintypes.LONG),
                ("biPlanes", wintypes.WORD),
                ("biBitCount", wintypes.WORD),
                ("biCompression", wintypes.DWORD),
                ("biSizeImage", wintypes.DWORD),
                ("biXPelsPerMeter", wintypes.LONG),
                ("biYPelsPerMeter", wintypes.LONG),
                ("biClrUsed", wintypes.DWORD),
                ("biClrImportant", wintypes.DWORD),
            ]

        bmi = BITMAPINFOHEADER()
        bmi.biSize = ctypes.sizeof(BITMAPINFOHEADER)
        bmi.biWidth = w
        bmi.biHeight = -h  # top-down DIB
        bmi.biPlanes = 1
        bmi.biBitCount = 32
        bmi.biCompression = 0

        buf = np.empty((h, w, 4), dtype=np.uint8)
        gdi32.GetDIBits(mem_dc, bmp, 0, h, buf.ctypes.data_as(ctypes.c_void_p), ctypes.byref(bmi), 0)

        gdi32.SelectObject(mem_dc, old_bmp)
        gdi32.DeleteObject(bmp)
        gdi32.DeleteDC(mem_dc)
        user32.ReleaseDC(window.hwnd, hwnd_dc)
        return cv2.cvtColor(buf, cv2.COLOR_BGRA2BGR)
    except Exception:
        return None


def capture_window(window: WindowInfo, allow_printwindow_fallback: bool = True) -> np.ndarray:
    """Captures the client area of `window`, falling back to PrintWindow if occluded."""
    if window.is_minimized:
        raise RuntimeError("Cannot capture a minimized Solitaire window.")
    img = capture_rect(window.client_rect)
    if is_green_felt_board(img):
        return img
    if not allow_printwindow_fallback:
        return img
    # If another window (e.g. Discord/browser) covers Solitaire, try Win32 PrintWindow.
    pw_img = capture_window_printwindow(window)
    if pw_img is not None and is_green_felt_board(pw_img):
        return pw_img
    return img


def bring_window_to_front(window: WindowInfo, maximize: bool = False) -> None:
    """Brings the Solitaire window to the foreground (restoring if minimized)."""
    user32 = ctypes.windll.user32
    SW_MAXIMIZE = 3
    SW_RESTORE = 9
    if window.is_minimized or user32.IsIconic(window.hwnd):
        user32.ShowWindow(window.hwnd, SW_MAXIMIZE if maximize else SW_RESTORE)
    elif maximize:
        user32.ShowWindow(window.hwnd, SW_MAXIMIZE)
    user32.SetForegroundWindow(window.hwnd)


def set_window_exclude_from_capture(hwnd: int, exclude: bool = True) -> bool:
    """Excludes a window from screen capture APIs (mss/BitBlt/DXGI) while keeping it visible on screen.

    Uses Windows `SetWindowDisplayAffinity` with `WDA_EXCLUDEFROMCAPTURE` (0x11).
    """
    WDA_NONE = 0x00000000
    WDA_EXCLUDEFROMCAPTURE = 0x00000011
    affinity = WDA_EXCLUDEFROMCAPTURE if exclude else WDA_NONE
    try:
        return bool(ctypes.windll.user32.SetWindowDisplayAffinity(int(hwnd), affinity))
    except Exception:
        return False


def is_win_key_pressed() -> bool:
    """Returns True if either Left or Right Windows key is currently pressed."""
    user32 = ctypes.windll.user32
    VK_LWIN = 0x5B
    VK_RWIN = 0x5C
    return bool((user32.GetAsyncKeyState(VK_LWIN) & 0x8000) or (user32.GetAsyncKeyState(VK_RWIN) & 0x8000))


def is_focus_on_allowed_window(allowed_hwnds: set[int]) -> bool:
    """Returns True if the current foreground window belongs to `allowed_hwnds`."""
    try:
        fg = int(ctypes.windll.user32.GetForegroundWindow())
        if fg == 0:
            return False
        return fg in allowed_hwnds
    except Exception:
        return True


def capture_full_screen() -> np.ndarray:
    """Captures the primary monitor as a BGR numpy array."""
    enable_dpi_awareness()
    with mss.mss() as sct:
        shot = sct.grab(sct.monitors[1])
        img = np.array(shot, dtype=np.uint8)
        return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)


def images_diff_ratio(img_a: np.ndarray, img_b: np.ndarray, threshold: int = 18) -> float:
    """Computes fraction of pixels that changed significantly between two BGR screenshots."""
    if img_a.shape != img_b.shape:
        return 1.0
    diff = cv2.absdiff(img_a, img_b)
    gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
    changed = np.count_nonzero(gray > threshold)
    return float(changed) / float(gray.size)


def wait_until_rect_settled(
    rect: Rect,
    before_img: np.ndarray | None = None,
    initial_wait: float = 0.18,
    max_wait: float = 0.95,
    poll_interval: float = 0.045,
    diff_threshold: float = 0.0008,
    pixel_threshold: int = 10,
) -> float:
    """Waits (bounded) until pixels inside `rect` stop animating between consecutive grabs.

    Eliminates mid-animation captures (e.g., Windows 7 Solitaire's ~440ms Draw-3 3D flip)
    without wasting time once the card settles flat. Returns elapsed seconds.
    """
    import time

    t0 = time.perf_counter()
    if initial_wait > 0:
        time.sleep(initial_wait)
    try:
        prev = capture_rect(rect)
    except Exception:
        return time.perf_counter() - t0
    stable_ticks = 0
    while (time.perf_counter() - t0) < max_wait:
        time.sleep(poll_interval)
        try:
            cur = capture_rect(rect)
        except Exception:
            break
        d_prev = images_diff_ratio(prev, cur, threshold=pixel_threshold)
        prev = cur
        if d_prev <= diff_threshold:
            # Ensure we saw either a change from before_img OR two calm consecutive ticks
            if before_img is None or images_diff_ratio(before_img, cur, threshold=pixel_threshold) > diff_threshold:
                return time.perf_counter() - t0
            stable_ticks += 1
            if stable_ticks >= 2:
                return time.perf_counter() - t0
        else:
            stable_ticks = 0
    return time.perf_counter() - t0
