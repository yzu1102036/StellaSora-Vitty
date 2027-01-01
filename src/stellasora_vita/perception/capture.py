"""DPI-aware Win32 window locator and mss screen capturer for StellaSora.exe.

Attribution:
- Reused and refactored from user's previous ``stellasora-tower-rl/python/stella_assist/vision/capture.py``.
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wintypes
from dataclasses import dataclass
from pathlib import Path

import mss
import numpy as np

try:
    ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
except Exception:
    try:
        ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass

_user32 = ctypes.windll.user32
_kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
_TH32CS_SNAPPROCESS = 0x00000002
_INVALID_HANDLE_VALUE = wintypes.HANDLE(-1).value
_IGNORED_EXES = (
    "explorer.exe", "chrome.exe", "msedge.exe", "firefox.exe",
    "code.exe", "powershell.exe", "windowsterminal.exe",
)

_kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
_kernel32.OpenProcess.restype = wintypes.HANDLE
_kernel32.QueryFullProcessImageNameW.argtypes = [
    wintypes.HANDLE,
    wintypes.DWORD,
    wintypes.LPWSTR,
    ctypes.POINTER(wintypes.DWORD),
]
_kernel32.QueryFullProcessImageNameW.restype = wintypes.BOOL
_kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
_kernel32.CloseHandle.restype = wintypes.BOOL
_kernel32.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
_kernel32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE


class _PROCESSENTRY32W(ctypes.Structure):
    _fields_ = [
        ("dwSize", wintypes.DWORD),
        ("cntUsage", wintypes.DWORD),
        ("th32ProcessID", wintypes.DWORD),
        ("th32DefaultHeapID", ctypes.c_void_p),
        ("th32ModuleID", wintypes.DWORD),
        ("cntThreads", wintypes.DWORD),
        ("th32ParentProcessID", wintypes.DWORD),
        ("pcPriClassBase", ctypes.c_long),
        ("dwFlags", wintypes.DWORD),
        ("szExeFile", wintypes.WCHAR * 260),
    ]


_kernel32.Process32FirstW.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PROCESSENTRY32W)]
_kernel32.Process32FirstW.restype = wintypes.BOOL
_kernel32.Process32NextW.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PROCESSENTRY32W)]
_kernel32.Process32NextW.restype = wintypes.BOOL


def _exe_name_from_toolhelp(target_pid: int) -> str:
    """Fallback PID -> exe basename via CreateToolhelp32Snapshot (immune to err=5 / err=21)."""
    snap = _kernel32.CreateToolhelp32Snapshot(_TH32CS_SNAPPROCESS, 0)
    if not snap or snap == _INVALID_HANDLE_VALUE:
        return ""
    try:
        entry = _PROCESSENTRY32W()
        entry.dwSize = ctypes.sizeof(_PROCESSENTRY32W)
        if not _kernel32.Process32FirstW(snap, ctypes.byref(entry)):
            return ""
        while True:
            if int(entry.th32ProcessID) == target_pid:
                return Path(entry.szExeFile).name.lower()
            if not _kernel32.Process32NextW(snap, ctypes.byref(entry)):
                break
        return ""
    finally:
        _kernel32.CloseHandle(snap)


class _POINT(ctypes.Structure):
    _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]


@dataclass(frozen=True, slots=True)
class WindowRect:
    left: int
    top: int
    width: int
    height: int

    def norm_center_to_screen(self, box: tuple[float, float, float, float]) -> tuple[int, int]:
        cx = self.left + int(round(((box[0] + box[2]) * 0.5) * self.width))
        cy = self.top + int(round(((box[1] + box[3]) * 0.5) * self.height))
        return cx, cy

    def norm_point_to_screen(self, nx: float, ny: float) -> tuple[int, int]:
        return (
            self.left + int(round(nx * self.width)),
            self.top + int(round(ny * self.height)),
        )


def get_exe_name(hwnd: int) -> str:
    pid = wintypes.DWORD(0)
    _user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
    if not pid.value:
        return ""
    hproc = _kernel32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, pid.value)
    if hproc:
        try:
            size = wintypes.DWORD(512)
            buf = ctypes.create_unicode_buffer(512)
            if _kernel32.QueryFullProcessImageNameW(hproc, 0, buf, ctypes.byref(size)):
                return Path(buf.value).name.lower()
        finally:
            _kernel32.CloseHandle(hproc)
    return _exe_name_from_toolhelp(int(pid.value))


def get_client_rect(hwnd: int) -> WindowRect | None:
    if not _user32.IsWindow(hwnd) or _user32.IsIconic(hwnd):
        return None
    crect = wintypes.RECT()
    if not _user32.GetClientRect(hwnd, ctypes.byref(crect)):
        return None
    w = int(crect.right - crect.left)
    h = int(crect.bottom - crect.top)
    if w < 320 or h < 240:
        return None
    pt = _POINT(0, 0)
    if not _user32.ClientToScreen(hwnd, ctypes.byref(pt)):
        return None
    return WindowRect(int(pt.x), int(pt.y), w, h)


def game_executable(lang: str) -> str:
    """Use the same region aliases as Maa and never cross-bind CN and TW."""
    if lang.strip().lower() in {"tw", "zh_tw", "zh-tw", "zh_hant", "en", "jp", "ja", "kr", "ko"}:
        return "StellaSora.exe"
    return "xtlr.exe"


def find_game_hwnd(process_name: str = "StellaSora.exe") -> tuple[int, str, str] | None:
    """Locate the Stella Sora game window strictly by executable name."""
    target = process_name.lower()
    found: list[tuple[int, str, str]] = []
    EnumWindowsProc = ctypes.WINFUNCTYPE(ctypes.c_bool, wintypes.HWND, wintypes.LPARAM)

    def _cb(hwnd: int, _lp: int) -> bool:
        if not _user32.IsWindowVisible(hwnd) or get_client_rect(int(hwnd)) is None:
            return True
        exe = get_exe_name(int(hwnd))
        if exe in _IGNORED_EXES or "launcher" in exe:
            return True
        if exe == target:
            ln = _user32.GetWindowTextLengthW(hwnd)
            buf = ctypes.create_unicode_buffer(max(1, ln + 1))
            if ln > 0:
                _user32.GetWindowTextW(hwnd, buf, ln + 1)
            found.append((int(hwnd), buf.value.strip(), exe))
        return True

    _user32.EnumWindows(EnumWindowsProc(_cb), 0)
    return found[0] if found else None


class WindowCapturer:
    """Persistent mss capturer strictly bound to StellaSora.exe client area."""

    def __init__(self, process_name: str = "StellaSora.exe") -> None:
        self.process_name = process_name
        self.hwnd: int | None = None
        self.window_title: str = ""
        self.exe_name: str = ""
        self._sct = mss.mss()

    def ensure_window(self) -> WindowRect | None:
        if self.hwnd is not None:
            rect = get_client_rect(self.hwnd)
            if rect is not None and get_exe_name(self.hwnd) == self.process_name.lower():
                return rect
        res = find_game_hwnd(self.process_name)
        if res is None:
            self.hwnd = None
            return None
        self.hwnd, self.window_title, self.exe_name = res
        return get_client_rect(self.hwnd)

    def grab(self) -> tuple[np.ndarray | None, WindowRect | None]:
        rect = self.ensure_window()
        if rect is None:
            return None, None
        mon = {"left": rect.left, "top": rect.top, "width": rect.width, "height": rect.height}
        raw = self._sct.grab(mon)
        bgr = np.asarray(raw, dtype=np.uint8)[:, :, :3].copy()
        return bgr, rect
